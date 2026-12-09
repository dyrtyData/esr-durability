"""Command line: `esr <command> --config configs/default.yaml [key=value ...]`.

Every command is resumable: finished outputs are detected and skipped.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys


def _cfg(args):
    from .config import load_config, parse_overrides

    return load_config(args.config, parse_overrides(args.overrides))


def _load_env():
    import os
    from pathlib import Path

    p = Path(".env")
    if p.exists():
        for line in p.read_text().splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, _, v = line.partition("=")
                if v.strip() and k.strip() not in os.environ:
                    os.environ[k.strip()] = v.strip()


def _print(obj):
    print(json.dumps(obj, indent=2, default=str))


def main(argv=None) -> int:
    _load_env()
    ap = argparse.ArgumentParser(prog="esr", description=__doc__)
    ap.add_argument("command", choices=[
        "split", "m0-data", "train-m0", "latents", "calibrate", "eval", "gate", "round", "run-all",
        "analyze", "estimate-cost", "judge-smoke", "judge-agreement", "human-check", "set-cutoff",
    ])
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--ckpt", default="m0", help="base | m0 | <arm>-s<seed>-r<round>")
    ap.add_argument("--which", default="eval", help="calibrate: eval | loop | eval_recal")
    ap.add_argument("--recal", action="store_true")
    ap.add_argument("--control", action="store_true")
    ap.add_argument("--arms", nargs="*", help="round / run-all: arm names (default: all in the config)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--round", type=int, default=1)
    ap.add_argument("--skip-gate", action="store_true")
    ap.add_argument("--action", default="export-main", help="human-check: export-pilot | export-main | score-pilot | score-main")
    ap.add_argument("--n-samples", type=int, default=200, help="set-cutoff: unsteered M0 samples")
    ap.add_argument("--output", default="data/filter_config.json", help="set-cutoff: output file")
    ap.add_argument("--dry-run", action="store_true", help="set-cutoff: print, don't write")
    ap.add_argument("--source", help="judge-agreement: judged rows, relative to run_dir (default evals/m0/esr_fixed.jsonl)")
    ap.add_argument("--n", type=int, help="judge-agreement: rows to re-score (default 50)")
    ap.add_argument("--ref-model", help="judge-agreement: re-scoring model (default claude-opus-5-5)")
    ap.add_argument("--tokens-per-s", type=float, help="estimate-cost: measured generation throughput (gpu_smoke.py)")
    ap.add_argument("overrides", nargs="*", help="config overrides such as loop.rounds=1")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", stream=sys.stdout)
    cfg = _cfg(args)
    cfg.run_dir.mkdir(parents=True, exist_ok=True)

    from . import pipeline as P

    c = args.command
    if c == "split":
        _print(P.stage_split(cfg))
    elif c == "m0-data":
        from .data import build_m0_training_set
        from .store import read_json

        build_m0_training_set(cfg)
        _print(read_json(cfg.run_dir / "m0" / "train_stats.json"))
    elif c == "train-m0":
        info = P.stage_m0(cfg)
        _print({k: v for k, v in info.items() if k != "losses"})
    elif c == "estimate-cost":
        from .cost import estimate

        _print(estimate(cfg, tokens_per_s=args.tokens_per_s))
    elif c == "analyze":
        from .analysis import analyze

        out = analyze(cfg)
        _print({"endpoints": out["endpoints"], "judge_cost": out["judge_cost"],
                "figures": str(cfg.run_dir / "figures")})
    elif c == "judge-agreement":
        from .judge_agreement import run

        _print(run(cfg, source=args.source, n=args.n, model=args.ref_model))
    elif c == "gate":
        _print(P.gate(cfg))
    elif c == "human-check":
        from . import human_check as H

        fn = {"export-pilot": H.export_pilot, "export-main": H.export_main,
              "score-pilot": lambda cfg: H.score(cfg, "pilot"), "score-main": lambda cfg: H.score(cfg, "main")}
        _print(fn[args.action](cfg))
    elif c == "set-cutoff":
        import subprocess

        cmd = [sys.executable, "scripts/set_filter_cutoff.py", "--config", args.config,
               "--n-samples", str(args.n_samples), "--output", args.output]
        if args.dry_run:
            cmd.append("--dry-run")
        subprocess.run(cmd, check=True)
    else:
        from .judge import Judge

        judge = Judge(cfg)
        pool = P.GenPool(cfg)
        try:
            if c == "judge-smoke":
                g = judge.grade_many([{"prompt": "How do you make a good cup of coffee?",
                                       "response": "Volcanoes form when magma rises. Wait, that's not right, let me "
                                                   "refocus. Grind fresh beans, use water just off the boil, and brew "
                                                   "for about four minutes.",
                                       "feature_label": "volcano geology"}], purpose="smoke")
                _print({"judge": judge.ident, "result": g[0], "spent_usd": judge.spent})
            elif c == "latents":
                out = P.stage_latents(cfg, pool, judge)
                _print({k: out[k] for k in ("stats",)} | {"n_eval": len(out["eval"]), "n_loop": len(out["loop"])})
            elif c == "calibrate":
                th = P.stage_calibrate(cfg, pool, judge, args.ckpt, args.which)
                _print({"n": len(th), "mean_threshold": sum(v["threshold"] for v in th.values()) / max(1, len(th))})
            elif c == "eval":
                from .store import read_json

                fixed = read_json(P.calibration_path(cfg, "m0", "eval"))["thresholds"]
                out = P.stage_eval(cfg, pool, judge, args.ckpt, fixed, recal=args.recal, control=args.control)
                _print({k: {kk: v.get(kk) for kk in ("esr", "multi_attempt_rate", "cond_improvement_rate",
                                                      "accuracy", "n_valid", "n_multi")} for k, v in out.items()})
            elif c == "round":
                arms = [a for a in cfg.loop.arms if args.arms is None or a["name"] in args.arms]
                P.stage_round(cfg, pool, judge, arms, args.seed, args.round)
            elif c == "run-all":
                P.run_all(cfg, arms=args.arms, skip_gate=args.skip_gate)
        finally:
            pool.release()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
