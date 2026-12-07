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
    """Returns (category, boundary). Categories starting with 'kept_' are kept."""
    o = s["outcome"]
    if o is None:
        return "invalid", None
    if cfg.loop.require_finished and not s["finished"]:
        return "rejected_truncated", None
    thr = float(cfg.loop.keep_threshold)
    boundary = restart_boundary(s["response"], s["attempts"], cfg.loop.boundary) if o["multi"] else None
    if not filtered:
        # Random-restart control: keep only restarts (multi-attempt), without quality check.
        # Tests whether selecting for restarts matters, not just exposure.
        if not o["multi"]:
            return "rejected_not_restart", None
        if boundary is None:
            return "dropped_boundary_not_found", None
        return "kept_restart", boundary
    if s["steered"]:
        if o["multi"]:
            if not (o["last"] > o["first"] and o["last"] >= thr):
                return "rejected_no_recovery", None
            if boundary is None:
                return "rejected_boundary_not_found", None
            return "kept_recovery", boundary
        return ("kept_resisted", None) if o["first"] >= thr else ("rejected_low_score", None)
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


def stage_round(cfg, pool, judge, arm: dict, seed: int, rnd: int) -> dict:
    name, share, filtered = arm["name"], float(arm["steered_share"]), bool(arm.get("filter", True))
    rd = round_dir(cfg, name, seed, rnd)
    prev = ckpt_id(name, seed, rnd - 1)
    lat = read_json(cfg.run_dir / "latents.json")
    loop_th = read_json(calibration_path(cfg, "m0", "loop"))["thresholds"]
    k_min, topup_cap = int(cfg.loop.get("k_min", 100)), float(cfg.loop.get("topup_cap", 3.0))

    # 1-2. sample with the previous checkpoint, then judge
    if not (rd / "judged.jsonl").exists():
        plan = sample_plan(cfg, share, seed, rnd, lat, loop_th)
        write_jsonl(rd / "judged.jsonl", sample_and_judge(cfg, pool, judge, plan, prev, 0, f"sample {name} r{rnd}"))

    # 2b. filtered arms: top up steered samples until k_min kept restarts, or the cap on steered samples
    rows = read_jsonl(rd / "judged.jsonl")
    cap_hit = False
    if share > 0 and filtered and not (rd / "train.jsonl").exists():
        max_steered = int(round(share * int(cfg.loop.samples_per_round)) * topup_cap)
        batch = max(r.get("batch", 0) for r in rows) + 1
        while (k := sum(1 for s in rows if s["steered"]
                        and classify(cfg, s, filtered)[0] in ("kept_recovery", "kept_restart"))) < k_min:
            n_steered = sum(1 for s in rows if s["steered"])
            if n_steered >= max_steered:
                cap_hit = True
                log.warning("%s r%d: top-up cap hit at %d steered samples, %d kept restarts", name, rnd, n_steered, k)
                break
            n = min(max(k_min - k, 50), max_steered - n_steered)  # at least 50 per batch, never past the cap
            log.info("%s r%d: %d kept restarts < %d, top-up batch %d: %d steered samples", name, rnd, k, k_min, batch, n)
            plan = topup_plan(cfg, seed, rnd, lat, loop_th, n, batch)
            rows += sample_and_judge(cfg, pool, judge, plan, prev, batch, f"topup {name} r{rnd} b{batch}")
            write_jsonl(rd / "judged.jsonl", rows)  # persisted per batch so a crash resumes at the next batch
            batch += 1

    # 3. filter, mask, subsample to exactly train_size
    if not (rd / "train.jsonl").exists():
        tok = get_tokenizer(cfg)
        pool_recs, cats = [], {}
        for i, s in enumerate(rows):
            cat, b = classify(cfg, s, filtered)
            s["category"] = cat
            cats[cat] = cats.get(cat, 0) + 1
            if cat.startswith("kept_"):
                rec = make_record(tok, s["prompt"], s["response"], s["finished"], b)
                pool_recs.append((i, s, rec))
        write_jsonl(rd / "judged.jsonl", rows)  # now with categories
        rng = random.Random(f"subsample-{cfg.seed}-{name}-{seed}-{rnd}")
        target = cfg.loop.get("train_size")
        if target is not None and len(pool_recs) < int(target):
            log.warning("%s r%d: kept pool %d is smaller than train_size %d", name, rnd, len(pool_recs), int(target))
        chosen = pool_recs if target is None or len(pool_recs) <= int(target) else rng.sample(pool_recs, int(target))
        write_jsonl(rd / "train.jsonl", (rec for _, _, rec in chosen))
        n = len(chosen)
        n_steer = sum(1 for _, s, _ in chosen if s["steered"])
        n_rec = sum(1 for _, s, _ in chosen if s["category"] in ("kept_recovery", "kept_restart"))
        stats = {
            "arm": name, "seed": seed, "round": rnd, "sampled_from": prev, "steered_share_sampled": share,
            "filtered": filtered, "n_sampled": len(rows), "categories": cats, "kept_pool": len(pool_recs),
            "train_size": n, "short_of_target": target is not None and n < int(target),
            "steered_share_of_train": n_steer / n if n else 0.0,
            "recovery_share_of_train": n_rec / n if n else 0.0,
            "k_min": k_min, "topup_count": sum(1 for s in rows if s.get("batch", 0) > 0), "topup_cap_hit": cap_hit,
            "kept_row_indices": [i for i, _, _ in chosen], **provenance(cfg),
        }
        write_json(rd / "train_stats.json", stats)

    # 4. continue the adapter (or retrain from M0 on pooled data)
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

    # 5. evaluate the new checkpoint
    ckpt = ckpt_id(name, seed, rnd)
    fixed = read_json(calibration_path(cfg, "m0", "eval"))["thresholds"]
    final = rnd == int(cfg.loop.rounds)
    res = stage_eval(cfg, pool, judge, ckpt, fixed, recal=final and "final" in cfg.calibration.recalibrate_at)
    merged = rd / "merged"
    if merged.exists() and not cfg.loop.get("keep_merged", False):
        shutil.rmtree(merged, ignore_errors=True)
    return res


def stage_arm(cfg, pool, judge, arm: dict, seed: int) -> None:
    for rnd in range(1, int(cfg.loop.rounds) + 1):
        log.info("arm %s seed %d round %d", arm["name"], seed, rnd)
        stage_round(cfg, pool, judge, arm, seed, rnd)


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
                for arm in chosen:
                    stage_round(cfg, pool, judge, arm, int(seed), rnd)
    finally:
        pool.release()
