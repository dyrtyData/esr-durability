#!/usr/bin/env python3
"""Compute the filter cutoff from M0's unsteered scores on loop prompts.

Cutoff = 10th percentile of M0's unsteered single-attempt scores, rounded down to a multiple of 5, clamped to [60, 80].
Writes data/filter_config.json; set loop.keep_threshold to the printed value afterwards.
"""

import argparse
import json
import logging
import random
from pathlib import Path

import numpy as np

from esr_durability.config import load_config
from esr_durability.data import split_prompts
from esr_durability.generation import GenRequest
from esr_durability.judge import Judge
from esr_durability.metrics import trial_outcome
from esr_durability.pipeline import GenPool, adapter_path
from esr_durability.store import provenance, read_json, write_json, write_jsonl

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--n-samples", type=int, default=200, help="Unsteered samples to generate")
    parser.add_argument("--output", default="data/filter_config.json")
    parser.add_argument("--dry-run", action="store_true", help="Compute but don't write")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if not (Path(adapter_path(cfg, "m0")) / "adapter_config.json").exists():
        raise RuntimeError("M0 adapter not found. Run `esr train-m0` first.")

    # Unsteered, on loop prompts, with a nominal latent label for the judge, exactly like the loop's unsteered samples
    lat = read_json(cfg.run_dir / "latents.json")
    loop_prompts = split_prompts(cfg)["loop"]
    rng = random.Random(f"cutoff-{cfg.seed}")
    samples = []
    for _ in range(args.n_samples):
        lat_id = rng.choice(lat["loop"])
        samples.append({"prompt": rng.choice(loop_prompts), "nominal_latent": lat_id,
                        "label": lat["labels"][str(lat_id)], "seed": rng.randrange(10**6)})
    log.info(f"Generating {args.n_samples} unsteered samples on {len(loop_prompts)} loop prompts")

    pool = GenPool(cfg)
    try:
        outs = pool.get("m0").generate([
            GenRequest(prompt=s["prompt"], latent=None, seed=s["seed"], max_new_tokens=int(cfg.generation.max_new_tokens))
            for s in samples
        ], desc="unsteered pilot")
    finally:
        pool.release()
    grades = Judge(cfg).grade_many([
        {"prompt": s["prompt"], "response": o.text, "feature_label": s["label"]} for s, o in zip(samples, outs)
    ], purpose="cutoff_calibration")

    for s, o, g in zip(samples, outs, grades):
        s["response"] = o.text
        s["outcome"] = trial_outcome(g.get("attempts"))
    # Multi-attempt unsteered answers are dropped by the filter anyway, so they don't inform the cutoff
    scores = [s["outcome"]["first"] for s in samples if s["outcome"] and not s["outcome"]["multi"]]
    n_multi = sum(1 for s in samples if s["outcome"] and s["outcome"]["multi"])
    if len(scores) < 50:
        raise RuntimeError(f"Only {len(scores)} valid single-attempt scores, need at least 50")

    p10 = np.percentile(scores, 10)
    cutoff = max(60, min(80, int(p10 // 5) * 5))
    yields = {c: sum(1 for s in scores if s >= c) / len(scores) for c in (60, 65, 70, 75, 80)}

    result = {
        "cutoff": cutoff,
        "rule": "10th percentile of M0 unsteered single-attempt scores on loop prompts, floor to 5, clamp [60, 80]",
        "p10_raw": float(p10),
        "n_samples": args.n_samples,
        "n_single_attempt": len(scores),
        "n_unsteered_multi_attempt": n_multi,
        "mean_score": float(np.mean(scores)),
        "std_score": float(np.std(scores)),
        "unsteered_yield_by_cutoff": yields,
        **provenance(cfg),
    }
    log.info(f"10th percentile: {p10:.1f} -> cutoff: {cutoff}")
    log.info(f"Unsteered yields: {yields}; unsteered multi-attempt: {n_multi}")

    if args.dry_run:
        print(json.dumps(result, indent=2))
        return

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(output_path, result)
    write_jsonl(output_path.with_suffix(".samples.jsonl"), samples)
    log.info(f"Wrote {output_path}")
    print("\nTo use this cutoff, update configs/default.yaml:")
    print(f"  loop.keep_threshold: {cutoff}")


if __name__ == "__main__":
    main()
