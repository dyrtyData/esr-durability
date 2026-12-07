"""Stage orchestration. Every stage writes its outputs atomically and is skipped when they exist, so any command
can be re-run after a crash and resumes at the first missing step.

Checkpoint ids: base | m0 | <arm>-s<seed>-r<round>
"""

from __future__ import annotations

import logging
import random
import shutil
from pathlib import Path

from .calibrate import calibrate
from .data import build_m0_training_set, split_prompts
from .evaluate import eval_dir, eval_esr, eval_gsm8k, eval_unsteered
from .generation import GenRequest, Generator, get_tokenizer
from .judge import Judge
from .latents import labels_of, select_latents
from .metrics import trial_outcome
from .segments import make_record, restart_boundary
from .store import provenance, read_json, read_jsonl, write_json, write_jsonl
from .training import merge_adapter, train_lora

log = logging.getLogger(__name__)


# --- checkpoints ------------------------------------------------------------------------------------------------------

def ckpt_id(arm: str, seed: int, rnd: int) -> str:
    return "m0" if rnd == 0 else f"{arm}-s{seed}-r{rnd}"


def round_dir(cfg, arm: str, seed: int, rnd: int) -> Path:
    return cfg.run_dir / "arms" / arm / f"seed{seed}" / f"round{rnd}"


def adapter_path(cfg, ckpt: str) -> str | None:
    if ckpt == "base":
        return None
    if ckpt == "m0":
        return str(cfg.run_dir / "m0" / "adapter")
    arm, s, r = ckpt.rsplit("-", 2)
    return str(round_dir(cfg, arm, int(s[1:]), int(r[1:])) / "adapter")


class GenPool:
    """Keeps at most one checkpoint loaded on the GPU."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.gen: Generator | None = None

    def get(self, ckpt: str) -> Generator:
        if self.gen is not None and self.gen.checkpoint_id == ckpt:
            return self.gen
        self.release()
        backend = self.cfg.generation.backend
        if backend == "vllm_interp":
            from .vllm_backend import VLLMInterpGenerator

            self.gen = VLLMInterpGenerator(self.cfg, ckpt, adapter_path(self.cfg, ckpt))
        else:
            self.gen = Generator(self.cfg, ckpt, adapter_path(self.cfg, ckpt))
        return self.gen

    def release(self) -> None:
        if self.gen is not None:
            self.gen.close()
            self.gen = None


# --- setup stages -------------------------------------------------------------------------------------------------------

def stage_split(cfg) -> dict:
    return split_prompts(cfg)


def stage_latents(cfg, pool: GenPool, judge: Judge) -> dict:
    if (cfg.run_dir / "latents.json").exists():
        return read_json(cfg.run_dir / "latents.json")
    gen = pool.get("base") if cfg.generation.backend == "hf" else _hf_pool(cfg, pool, "base")
    return select_latents(cfg, gen, judge)


def _hf_pool(cfg, pool, ckpt):
    pool.release()
    pool.gen = Generator(cfg, ckpt, adapter_path(cfg, ckpt))  # relevance filter needs the HF feature readout
    return pool.gen


def stage_m0(cfg) -> dict:
    data = build_m0_training_set(cfg)
    return train_lora(cfg, data, cfg.run_dir / "m0" / "adapter", init_adapter=None,
                      epochs=int(cfg.m0.epochs), lr=float(cfg.m0.lr), seed=int(cfg.seed))


def calibration_path(cfg, ckpt: str, which: str) -> Path:
    return cfg.run_dir / "calibration" / f"{ckpt}_{which}.json"


def stage_calibrate(cfg, pool, judge, ckpt: str, which: str) -> dict:
    """which: 'eval' or 'loop' latents. Eval latents are probed on held-out prompts, loop latents on loop prompts."""
    path = calibration_path(cfg, ckpt, which)
    if path.exists():
        return read_json(path)["thresholds"]
    lat = read_json(cfg.run_dir / "latents.json")
    split = split_prompts(cfg)
    prompts = split["eval"] if which == "eval" else split["loop"]
    latents = lat["eval" if which.startswith("eval") else "loop"]
    calibrate(cfg, pool.get(ckpt), judge, latents, labels_of(lat), {l: prompts for l in latents}, path,
              tag=f"{ckpt}_{which}")
    return read_json(path)["thresholds"]


def stage_eval(cfg, pool, judge, ckpt: str, fixed_thresholds: dict, recal: bool = False, control: bool = False) -> dict:
    lat = read_json(cfg.run_dir / "latents.json")
    prompts = split_prompts(cfg)["eval"]
    out = {"esr_fixed": eval_esr(cfg, pool.get(ckpt), judge, lat, prompts, fixed_thresholds, "fixed")}
    if control:
        out["unsteered"] = eval_unsteered(cfg, pool.get(ckpt), judge, lat, prompts)
    if recal:
        th = fixed_thresholds if ckpt == "m0" else stage_calibrate(cfg, pool, judge, ckpt, "eval_recal")
        out["esr_recal"] = eval_esr(cfg, pool.get(ckpt), judge, lat, prompts, th, "recal")
    if cfg.eval.gsm8k_method == "lm_eval":
        pool.release()  # lm-eval runs in its own process and needs the GPU memory
    out["gsm8k"] = eval_gsm8k(cfg, ckpt, adapter_path(cfg, ckpt), lambda: pool.get(ckpt))
    return out


def gate(cfg) -> dict:
    """Monday go/no-go on M0 (fixed strength)."""
    b = read_json(eval_dir(cfg, "base") / "esr_fixed.summary.json")
    m = read_json(eval_dir(cfg, "m0") / "esr_fixed.summary.json")
    u = read_json(eval_dir(cfg, "m0") / "unsteered_control.summary.json")
    G = cfg.gate
    checks = {
        "m0_esr": {"value": m["esr"], "need": f">= {G.min_m0_esr}", "pass": m["esr"] >= G.min_m0_esr},
        "base_esr": {"value": b["esr"], "need": f"< {G.max_base_esr}", "pass": b["esr"] < G.max_base_esr},
        "gain_over_base": {"value": m["esr"] - b["esr"], "need": f">= {G.min_gain_over_base}",
                           "pass": m["esr"] - b["esr"] >= G.min_gain_over_base},
        "unsteered_multi_attempt": {"value": u["n_multi"], "need": f"<= {G.max_unsteered_multi_attempt}",
                                    "pass": u["n_multi"] <= G.max_unsteered_multi_attempt},
    }
    res = {"pass": all(c["pass"] for c in checks.values()), "checks": checks, **provenance(cfg)}
    write_json(cfg.run_dir / "gate.json", res)
    return res


def stage_setup(cfg, pool, judge, need_judge: bool = True) -> None:
    """Split -> latents -> M0 -> calibrate on M0 -> base & M0 evals -> gate."""
    stage_split(cfg)
    stage_m0(cfg)
    stage_latents(cfg, pool, judge)
    th_eval = stage_calibrate(cfg, pool, judge, "m0", "eval")
    stage_calibrate(cfg, pool, judge, "m0", "loop")
    stage_eval(cfg, pool, judge, "base", th_eval, control=True)
    stage_eval(cfg, pool, judge, "m0", th_eval, control=True, recal="m0" in cfg.calibration.recalibrate_at)
    g = gate(cfg)
    log.info("gate: %s", "PASS" if g["pass"] else "FAIL")


# --- loop ---------------------------------------------------------------------------------------------------------------

def sample_plan(cfg, share: float, seed: int, rnd: int, lat: dict, loop_th: dict) -> list[dict]:
    """The round's samples_per_round sample specs. Seeded by (seed, round, share) but not the arm name, so arms with the same share
    and the same starting checkpoint (round 1 of 30pct-filtered and 30pct-random) draw identical samples and share the cache."""
    split = split_prompts(cfg)
    rng = random.Random(f"plan-{cfg.seed}-{seed}-{rnd}-{share}")
    n = int(cfg.loop.samples_per_round)
    n_steer = int(round(share * n))
    plan = []
    for i in range(n):
        steered = i < n_steer
        lat_id = rng.choice(lat["loop"])
        plan.append({
            "prompt": rng.choice(split["loop"]), "steered": steered,
            "latent": lat_id if steered else None,
            "nominal_latent": lat_id,
            "label": lat["labels"][str(lat_id)],
            "strength": float(loop_th[str(lat_id)]["threshold"]) if steered else 0.0,
            "seed": rng.randrange(10**6),
        })
    rng.shuffle(plan)
    return plan


def classify(cfg, s: dict, filtered: bool) -> tuple[str, int | None]:
    """Returns (category, boundary). Categories starting with 'kept_' are kept. Steered samples are kept only as
    restarts: any restart in the random-restart arm, a correct one (last > first, last >= cutoff) in filtered arms.
    Unsteered samples get the same rule in every arm, so the two 30% arms differ only in restart correctness."""
    o = s["outcome"]
    if o is None:
        return "invalid", None
    if cfg.loop.require_finished and not s["finished"]:
        return "rejected_truncated", None
    thr = float(cfg.loop.keep_threshold)
    boundary = restart_boundary(s["response"], s["attempts"], cfg.loop.boundary) if o["multi"] else None
    if s["steered"]:
        if not o["multi"]:
            return "rejected_not_restart", None
        if filtered and not (o["last"] > o["first"] and o["last"] >= thr):
            return "rejected_no_recovery", None
        if boundary is None:
            return "rejected_boundary_not_found", None
        return ("kept_recovery" if filtered else "kept_restart"), boundary
    if o["multi"]:
        return "rejected_unsteered_multi", None
    return ("kept_unsteered", None) if o["first"] >= thr else ("rejected_low_score", None)


def topup_plan(cfg, seed: int, rnd: int, lat: dict, loop_th: dict, n: int, batch: int) -> list[dict]:
    """n extra steered sample specs for top-up batch `batch`. Seeded without the arm name, like sample_plan."""
    split = split_prompts(cfg)
    rng = random.Random(f"topup-{cfg.seed}-{seed}-{rnd}-{batch}")
    plan = []
    for _ in range(n):
        lat_id = rng.choice(lat["loop"])
        plan.append({
            "prompt": rng.choice(split["loop"]), "steered": True,
            "latent": lat_id,
            "nominal_latent": lat_id,
            "label": lat["labels"][str(lat_id)],
            "strength": float(loop_th[str(lat_id)]["threshold"]),
            "seed": rng.randrange(10**6),
        })
    return plan


def sample_and_judge(cfg, pool, judge, plan: list[dict], prev: str, batch: int, desc: str) -> list[dict]:
    outs = pool.get(prev).generate([GenRequest(prompt=p["prompt"], latent=p["latent"], strength=p["strength"],
                                               seed=p["seed"], max_new_tokens=int(cfg.generation.max_new_tokens))
                                    for p in plan], desc=desc)
    grades = judge.grade_many([{"prompt": p["prompt"], "response": o.text, "feature_label": p["label"]}
                               for p, o in zip(plan, outs)], purpose="loop_filter")
    return [{**p, "sampled_from": prev, "response": o.text, "finished": o.finished,
             "attempts": g.get("attempts"), "judge_error": g.get("error"), "judge_raw": g.get("raw_response"),
             "judge_usage": g.get("usage"), "outcome": trial_outcome(g.get("attempts")), "batch": batch}
            for p, o, g in zip(plan, outs, grades)]


RESTART_KEPT = ("kept_recovery", "kept_restart")


def stage_sample(cfg, pool, judge, arm: dict, seed: int, rnd: int) -> None:
    """Sample with the previous checkpoint and judge; arms with steered samples then top up until k_min kept restarts
    or until steered samples reach topup_cap x the planned count."""
    name, share, filtered = arm["name"], float(arm["steered_share"]), bool(arm.get("filter", True))
    rd = round_dir(cfg, name, seed, rnd)
    if (rd / "train.jsonl").exists():
        return
    prev = ckpt_id(name, seed, rnd - 1)
    lat = read_json(cfg.run_dir / "latents.json")
    loop_th = read_json(calibration_path(cfg, "m0", "loop"))["thresholds"]
    if not (rd / "judged.jsonl").exists():
        plan = sample_plan(cfg, share, seed, rnd, lat, loop_th)
        write_jsonl(rd / "judged.jsonl", sample_and_judge(cfg, pool, judge, plan, prev, 0, f"sample {name} r{rnd}"))
    if share == 0:
        return
    rows = read_jsonl(rd / "judged.jsonl")
    k_min, topup_cap = int(cfg.loop.k_min), float(cfg.loop.topup_cap)
    max_steered = int(round(share * int(cfg.loop.samples_per_round)) * topup_cap)
    batch = max(r.get("batch", 0) for r in rows) + 1
    while (k := sum(1 for s in rows if s["steered"] and classify(cfg, s, filtered)[0] in RESTART_KEPT)) < k_min:
        n_steered = sum(1 for s in rows if s["steered"])
        if n_steered >= max_steered:
            log.warning("%s r%d: top-up cap hit at %d steered samples, %d kept restarts", name, rnd, n_steered, k)
            break
        n = min(max(k_min - k, 50), max_steered - n_steered)  # at least 50 per batch, never past the cap
        log.info("%s r%d: %d kept restarts < %d, top-up batch %d: %d steered samples", name, rnd, k, k_min, batch, n)
        plan = topup_plan(cfg, seed, rnd, lat, loop_th, n, batch)
        rows += sample_and_judge(cfg, pool, judge, plan, prev, batch, f"topup {name} r{rnd} b{batch}")
        write_jsonl(rd / "judged.jsonl", rows)  # persisted per batch so a crash resumes at the next batch
        batch += 1


def build_training_sets(cfg, arms: list[dict], seed: int, rnd: int) -> None:
    """Build every arm's training set for one round together. Arms with the same steered share > 0 (the two 30% arms)
    get the same number k of steered restarts, k = min over those arms of their kept restarts. Every arm gets the same
    total (train_size unless a pool is short); the rest is unsteered. Unsteered records are subsampled with a seed
    that excludes the arm name, so round 1 of the 30% arms (identical samples) trains on identical unsteered data."""
    if all((round_dir(cfg, a["name"], seed, rnd) / "train.jsonl").exists() for a in arms):
        return
    names = {a["name"] for a in arms}
    for a in cfg.loop.arms:
        partners = {b["name"] for b in cfg.loop.arms if float(b["steered_share"]) == float(a["steered_share"])}
        if a["name"] in names and float(a["steered_share"]) > 0 and not partners <= names:
            raise ValueError(f"{a['name']} shares k with {sorted(partners)}; run them in the same round")
    rows, cls, steered, unsteered = {}, {}, {}, {}
    for a in arms:
        n, filtered = a["name"], bool(a.get("filter", True))
        rows[n] = read_jsonl(round_dir(cfg, n, seed, rnd) / "judged.jsonl")
        cls[n] = [classify(cfg, s, filtered) for s in rows[n]]
        steered[n] = [i for i, (c, _) in enumerate(cls[n]) if rows[n][i]["steered"] and c in RESTART_KEPT]
        unsteered[n] = [i for i, (c, _) in enumerate(cls[n]) if not rows[n][i]["steered"] and c == "kept_unsteered"]
    k_of = {}
    for share in {float(a["steered_share"]) for a in arms} - {0.0}:
        group = [a["name"] for a in arms if float(a["steered_share"]) == share]
        k_of.update({n: min(len(steered[m]) for m in group) for n in group})
    target = int(cfg.loop.train_size)
    total = min([target] + [len(unsteered[a["name"]]) + k_of.get(a["name"], 0) for a in arms])
    tok = get_tokenizer(cfg)
    for a in arms:
        n, share, filtered = a["name"], float(a["steered_share"]), bool(a.get("filter", True))
        rd = round_dir(cfg, n, seed, rnd)
        k = min(k_of.get(n, 0), total)
        if total < target:
            log.warning("%s r%d: training set %d is smaller than train_size %d", n, rnd, total, target)
        chosen = (random.Random(f"steered-{cfg.seed}-{n}-{seed}-{rnd}").sample(steered[n], k)
                  + random.Random(f"unsteered-{cfg.seed}-{seed}-{rnd}-{share}").sample(unsteered[n], total - k))
        cats: dict = {}
        for s, (c, _) in zip(rows[n], cls[n]):
            s["category"] = c
            cats[c] = cats.get(c, 0) + 1
        write_jsonl(rd / "judged.jsonl", rows[n])  # now with categories
        write_jsonl(rd / "train.jsonl", (make_record(tok, rows[n][i]["prompt"], rows[n][i]["response"],
                                                     rows[n][i]["finished"], cls[n][i][1]) for i in chosen))
        write_json(rd / "train_stats.json", {
            "arm": n, "seed": seed, "round": rnd, "sampled_from": ckpt_id(n, seed, rnd - 1),
            "steered_share_sampled": share, "filtered": filtered, "n_sampled": len(rows[n]), "categories": cats,
            "kept_pool": len(steered[n]) + len(unsteered[n]), "restarts_available": len(steered[n]),
            "k": k, "k_min": int(cfg.loop.k_min),
            # for the random-restart arm: how many of its k restarts would also have passed the filter
            "k_correct_by_chance": None if filtered else sum(
                classify(cfg, rows[n][i], True)[0] == "kept_recovery" for i in chosen[:k]),
            "topup_count": sum(1 for s in rows[n] if s.get("batch", 0) > 0),
            "topup_cap_hit": share > 0 and len(steered[n]) < int(cfg.loop.k_min),
            "train_size": total, "short_of_target": total < target,
            "steered_share_of_train": k / total if total else 0.0,
            "recovery_share_of_train": k / total if total else 0.0,
            "kept_row_indices": chosen, **provenance(cfg),
        })
    validate_round(cfg, arms, seed, rnd)


def validate_round(cfg, arms: list[dict], seed: int, rnd: int) -> None:
    """Invariants of one round's training sets, checked from the files on disk. Raises AssertionError."""
    split, lat = split_prompts(cfg), read_json(cfg.run_dir / "latents.json")
    loop_prompts, loop_latents, eval_latents = set(split["loop"]), set(lat["loop"]), set(lat["eval"])
    stats = {}
    for a in arms:
        n = a["name"]
        rd = round_dir(cfg, n, seed, rnd)
        st = stats[n] = read_json(rd / "train_stats.json")
        rows = read_jsonl(rd / "judged.jsonl")
        used = [rows[i] for i in st["kept_row_indices"]]
        assert st.get("config_hash") and st.get("git_sha"), f"{n}: train_stats.json lacks provenance"
        assert sum(1 for _ in open(rd / "train.jsonl")) == len(used) == st["train_size"], f"{n}: size mismatch"
        prev = ckpt_id(n, seed, rnd - 1)
        assert all(r["sampled_from"] == prev and "seed" in r for r in used), f"{n}: record not from {prev}"
        assert all(r["prompt"] in loop_prompts for r in used), f"{n}: eval prompt in training data"
        assert all(r["latent"] in loop_latents and r["latent"] not in eval_latents for r in used if r["steered"]), \
            f"{n}: non-loop latent in training data"
        assert not any(r["outcome"]["multi"] for r in used if not r["steered"]), f"{n}: unsteered restart in training"
        assert all(r["category"] in RESTART_KEPT for r in used if r["steered"]), f"{n}: steered non-restart in training"
        assert sum(r["steered"] for r in used) == st["k"], f"{n}: steered count != k"
        if float(a["steered_share"]) == 0:
            assert st["k"] == 0, f"{n}: steered records in a 0% arm"
    assert len({s["train_size"] for s in stats.values()}) == 1, f"unequal training-set sizes: {stats.keys()}"
    for share in {float(a["steered_share"]) for a in arms} - {0.0}:
        ks = {stats[a["name"]]["k"] for a in arms if float(a["steered_share"]) == share}
        assert len(ks) == 1, f"unequal k at steered share {share}: {ks}"


def stage_train_eval(cfg, pool, judge, arm: dict, seed: int, rnd: int) -> dict:
    name = arm["name"]
    rd = round_dir(cfg, name, seed, rnd)
    prev = ckpt_id(name, seed, rnd - 1)
    # continue the adapter (or retrain from M0 on pooled data)
    init = adapter_path(cfg, prev)
    data = rd / "train.jsonl"
    if cfg.loop.adapter_mode == "reset":
        init = adapter_path(cfg, "m0")
        pooled = [r for k in range(1, rnd + 1) for r in read_jsonl(round_dir(cfg, name, seed, k) / "train.jsonl")]
        data = rd / "train_pooled.jsonl"
        write_jsonl(data, pooled)
    if not (rd / "adapter" / "adapter_config.json").exists():
        pool.release()
        train_lora(cfg, data, rd / "adapter", init_adapter=init, epochs=int(cfg.train.epochs),
                   lr=float(cfg.train.lr), seed=int(cfg.seed) * 1000 + seed * 10 + rnd)
    # evaluate the new checkpoint, with the unsteered control (mean first-attempt score, unsteered restarts)
    ckpt = ckpt_id(name, seed, rnd)
    fixed = read_json(calibration_path(cfg, "m0", "eval"))["thresholds"]
    final = rnd == int(cfg.loop.rounds)
    res = stage_eval(cfg, pool, judge, ckpt, fixed, recal=final and "final" in cfg.calibration.recalibrate_at,
                     control=True)
    merged = rd / "merged"
    if merged.exists() and not cfg.loop.get("keep_merged", False):
        shutil.rmtree(merged, ignore_errors=True)
    return res


def stage_round(cfg, pool, judge, arms: list[dict], seed: int, rnd: int) -> None:
    """One round for several arms: sample (+ top-up) every arm, build all training sets together, train and eval."""
    for arm in arms:
        stage_sample(cfg, pool, judge, arm, seed, rnd)
    build_training_sets(cfg, arms, seed, rnd)
    for arm in arms:
        stage_train_eval(cfg, pool, judge, arm, seed, rnd)


def run_all(cfg, arms: list[str] | None = None, skip_gate: bool = False) -> None:
    judge = Judge(cfg)
    pool = GenPool(cfg)
    try:
        stage_setup(cfg, pool, judge)
        g = read_json(cfg.run_dir / "gate.json")
        if not g["pass"] and not skip_gate:
            log.error("M0 failed the go/no-go gate; stopping before the loop (use --skip-gate to override)")
            return
        # round-robin by round so every core arm gets round 1 before any arm gets round 2
        chosen = [a for a in cfg.loop.arms if arms is None or a["name"] in arms]
        for rnd in range(1, int(cfg.loop.rounds) + 1):
            for seed in cfg.loop.seeds:
                stage_round(cfg, pool, judge, chosen, int(seed), rnd)
    finally:
        pool.release()
