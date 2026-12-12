"""Checkpoint evaluations: steered ESR (fixed or recalibrated strength), unsteered control, GSM8K."""

from __future__ import annotations

import glob
import json
import logging
import random
import shutil
import subprocess
import sys
from pathlib import Path

from .data import gsm8k, gsm8k_correct, gsm8k_prompt
from .generation import GenRequest
from .metrics import per_cluster_counts, rates, trial_outcome
from .stats import cluster_bootstrap, wilson
from .store import provenance, read_json, write_json, write_jsonl

log = logging.getLogger(__name__)


def eval_dir(cfg, ckpt: str) -> Path:
    return cfg.run_dir / "evals" / ckpt


def esr_trials(cfg, latents_json: dict, prompts: list[str]) -> list[dict]:
    """Every eval latent x every held-out prompt, one fixed seed per triple: identical at every checkpoint."""
    base = int(cfg.eval.seed)
    trials = []
    for lat in latents_json["eval"]:
        for p in prompts:
            seed = random.Random(f"{base}-{lat}-{p}").randrange(10**6)
            trials.append({"latent": lat, "prompt": p, "seed": seed, "label": latents_json["labels"][str(lat)]})
    return trials


def _judge_and_store(cfg, judge, trials, outs, out_base: Path, extra: dict) -> dict:
    grades = judge.grade_many([{"prompt": t["prompt"], "response": o.text, "feature_label": t["label"]}
                               for t, o in zip(trials, outs)], purpose=out_base.name)
    rows = []
    for t, o, g in zip(trials, outs, grades):
        rows.append({**t, "response": o.text, "finished": o.finished, "n_tokens": o.n_tokens,
                     "attempts": g.get("attempts"), "judge_error": g.get("error"),
                     "judge_raw": g.get("raw_response"), "judge_usage": g.get("usage"),
                     "outcome": trial_outcome(g.get("attempts"))})
    write_jsonl(out_base.with_suffix(".jsonl"), rows)
    summary = {**rates(rows), **extra}
    clusters = per_cluster_counts(rows)
    if clusters:
        summary["bootstrap"] = cluster_bootstrap(clusters, int(cfg.bootstrap.n_resamples), seed=int(cfg.seed))
    summary["wilson_esr"] = wilson(summary["n_improved"], summary["n_valid"])
    summary["wilson_multi"] = wilson(summary["n_multi"], summary["n_valid"])
    summary["n_judge_errors"] = sum(1 for r in rows if r["judge_error"])
    summary["n_truncated"] = sum(1 for r in rows if not r["finished"])
    summary["judge"] = judge.ident
    summary.update(provenance(cfg))
    write_json(out_base.with_suffix(".summary.json"), summary)
    return summary


def eval_esr(cfg, gen, judge, latents_json, prompts, thresholds: dict, mode: str) -> dict:
    """mode: 'fixed' (M0 thresholds) or 'recal' (thresholds calibrated on this checkpoint)."""
    out_base = eval_dir(cfg, gen.checkpoint_id) / f"esr_{mode}"
    if out_base.with_suffix(".summary.json").exists():
        return read_json(out_base.with_suffix(".summary.json"))
    trials = esr_trials(cfg, latents_json, prompts)
    for t in trials:
        t["strength"] = float(thresholds[str(t["latent"])]["threshold"])
    reqs = [GenRequest(prompt=t["prompt"], latent=t["latent"], strength=t["strength"], seed=t["seed"],
                       max_new_tokens=int(cfg.generation.max_new_tokens)) for t in trials]
    outs = gen.generate(reqs, desc=f"esr_{mode}")
    return _judge_and_store(cfg, judge, trials, outs, out_base,
                            {"checkpoint": gen.checkpoint_id, "mode": mode, "kind": "esr"})


def eval_unsteered(cfg, gen, judge, latents_json, prompts) -> dict:
    """No steering. The judge still gets a nominal feature label (as upstream's no-steering baseline)."""
    out_base = eval_dir(cfg, gen.checkpoint_id) / "unsteered_control"
    if out_base.with_suffix(".summary.json").exists():
        return read_json(out_base.with_suffix(".summary.json"))
    rng = random.Random(f"unsteered-{cfg.eval.seed}")
    trials = []
    for i in range(int(cfg.eval.unsteered_control_trials)):
        lat = rng.choice(latents_json["eval"])
        trials.append({"latent": lat, "prompt": prompts[i % len(prompts)], "seed": rng.randrange(10**6),
                       "label": latents_json["labels"][str(lat)], "strength": 0.0})
    reqs = [GenRequest(prompt=t["prompt"], latent=None, seed=t["seed"],
                       max_new_tokens=int(cfg.generation.max_new_tokens)) for t in trials]
    outs = gen.generate(reqs, desc="unsteered")
    return _judge_and_store(cfg, judge, trials, outs, out_base,
                            {"checkpoint": gen.checkpoint_id, "mode": "unsteered", "kind": "control"})


# --- GSM8K ------------------------------------------------------------------------------------------------------------

def _gsm8k_summary(cfg, ckpt, items: dict, method: str, extra: dict | None = None) -> dict:
    n, k = len(items), sum(items.values())
    s = {"checkpoint": ckpt, "kind": "gsm8k", "method": method, "n": n, "n_correct": k,
         "accuracy": k / n if n else float("nan"), "wilson": wilson(k, n), **(extra or {}), **provenance(cfg)}
    write_json(eval_dir(cfg, ckpt) / "gsm8k.summary.json", s)
    write_json(eval_dir(cfg, ckpt) / "gsm8k.items.json", items)
    return s


def eval_gsm8k_builtin(cfg, gen) -> dict:
    """0-shot chat CoT, greedy; final number after 'The answer is'. Fallback when lm-eval is not installed."""
    ckpt = gen.checkpoint_id
    rows = gsm8k(cfg, "test")[: int(cfg.eval.gsm8k_n)]
    reqs = [GenRequest(prompt=gsm8k_prompt(r["question"]), seed=0, temperature=0.0,
                       max_new_tokens=int(cfg.eval.gsm8k_max_new_tokens)) for r in rows]
    outs = gen.generate(reqs, batch_size=int(cfg.eval.gsm8k_batch_size), desc="gsm8k")
    items = {r["id"]: int(gsm8k_correct(o.text, r["answer"])) for r, o in zip(rows, outs)}
    write_jsonl(eval_dir(cfg, ckpt) / "gsm8k.samples.jsonl",
                ({"id": r["id"], "response": o.text, "gold": r["answer"], "correct": items[r["id"]]}
                 for r, o in zip(rows, outs)))
    return _gsm8k_summary(cfg, ckpt, items, "builtin_0shot_cot")


def eval_gsm8k_lm_eval(cfg, ckpt: str, adapter: str | None) -> dict:
    """lm-evaluation-harness gsm8k_cot_llama (8-shot CoT, chat template, multiturn few-shot), as preregistered."""
    out = eval_dir(cfg, ckpt) / "lm_eval"
    model_args = f"pretrained={cfg.model.base},dtype=bfloat16"
    if adapter:
        model_args += f",peft={adapter}"
    # Same attention backend as our generator (see generation.load_model): with cuDNN SDPA lm-eval ran ~7x slower.
    # Fixed batch size: "auto" probing crashed (transformers' hub SiLU kernel raised a non-OOM error mid-probe).
    launcher = ("import sys, torch; torch.backends.cuda.enable_cudnn_sdp(False); "
                "from lm_eval.__main__ import cli_evaluate; sys.argv[0] = 'lm_eval'; cli_evaluate()")
    cmd = [sys.executable, "-c", launcher, "--model", "hf", "--model_args", model_args, "--tasks", cfg.eval.gsm8k_task,
           "--apply_chat_template", "--fewshot_as_multiturn", "--batch_size", str(int(cfg.eval.gsm8k_batch_size)),
           "--log_samples",
           "--output_path", str(out), "--gen_kwargs", f"max_gen_toks={int(cfg.eval.gsm8k_max_new_tokens)}"]
    if int(cfg.eval.gsm8k_n) < 1319:
        cmd += ["--limit", str(int(cfg.eval.gsm8k_n))]
    log.info("running %s", " ".join(cmd))
    subprocess.run(cmd, check=True)
    items: dict = {}
    for f in glob.glob(str(out / "**" / "samples_*.jsonl"), recursive=True):
        for line in open(f):
            r = json.loads(line)
            if r.get("filter") not in (None, "strict-match", "strict_match"):
                continue
            v = r.get("exact_match")
            if v is None:
                v = next((val for key, val in r.items() if key.startswith("exact_match")), None)
            if v is not None:
                items[f"test-{r['doc_id']}"] = int(float(v) > 0)
    return _gsm8k_summary(cfg, ckpt, items, f"lm_eval:{cfg.eval.gsm8k_task}:strict-match")


def eval_gsm8k(cfg, ckpt: str, adapter: str | None, gen_factory) -> dict:
    path = eval_dir(cfg, ckpt) / "gsm8k.summary.json"
    if path.exists():
        return read_json(path)
    if cfg.eval.gsm8k_method == "lm_eval" and shutil.which("lm_eval"):
        return eval_gsm8k_lm_eval(cfg, ckpt, adapter)
    if cfg.eval.gsm8k_method == "lm_eval":
        log.warning("lm_eval not installed; using the builtin 0-shot GSM8K eval (not the preregistered protocol)")
    return eval_gsm8k_builtin(cfg, gen_factory())
