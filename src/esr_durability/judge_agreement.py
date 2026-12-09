"""Judge agreement check: a stronger model (default Claude Opus 5.5) re-scores a sample of rows the main judge
(default Claude Haiku 5.5) already graded, with the same prompt, and we report how often they agree.

Agreement is reported on what the pipeline uses: multi-attempt or not, improved or not, the keep decision
(keep_threshold), and the first and last scores. Low agreement on multi / improved means ESR itself is noisy.
"""

from __future__ import annotations

import copy
import random

from scipy.stats import spearmanr

from .human_check import _kappa, _judge_keep_pilot
from .judge import Judge
from .metrics import trial_outcome
from .store import read_jsonl, write_json, write_jsonl


def _sample(cfg, rows: list[dict], n: int) -> list[dict]:
    rng = random.Random(f"judge-agreement-{cfg.seed}")
    multi = [r for r in rows if r["outcome"]["multi"]]
    single = [r for r in rows if not r["outcome"]["multi"]]
    k = min(n // 2, len(multi))
    pick = rng.sample(multi, k) + rng.sample(single, min(n - k, len(single)))
    return pick


def _rate(a: list[bool], b: list[bool]) -> dict:
    n = len(a)
    return {"agree": sum(x == y for x, y in zip(a, b)) / n if n else float("nan"), "kappa": _kappa(a, b),
            "main_yes": sum(a), "ref_yes": sum(b)}


def run(cfg, source: str | None = None, n: int | None = None, model: str | None = None) -> dict:
    ag = dict(cfg.judge.get("agreement") or {})
    source = source or ag.get("source", "evals/m0/esr_fixed.jsonl")
    n = int(n or ag.get("n", 50))
    model = model or ag.get("model", "claude-opus-5-5")
    path = cfg.run_dir / source
    rows = [r for r in read_jsonl(path) if r.get("outcome")]
    if not rows:
        raise RuntimeError(f"no judged rows with an outcome in {path}")
    items = _sample(cfg, rows, n)

    ref_cfg = copy.deepcopy(cfg)
    ref_cfg["judge"]["model"] = model
    ref = Judge(ref_cfg)  # same cache and ledger; the model is part of the cache key
    grades = ref.grade_many([{"prompt": r["prompt"], "response": r["response"], "feature_label": r["label"]}
                             for r in items], purpose="judge_agreement")

    out_rows, pairs = [], []
    for r, g in zip(items, grades):
        ro = trial_outcome(g.get("attempts"))
        out_rows.append({"prompt": r["prompt"], "response": r["response"], "label": r["label"],
                         "main_outcome": r["outcome"], "ref_outcome": ro, "ref_attempts": g.get("attempts"),
                         "ref_error": g.get("error")})
        if ro:
            pairs.append((r["outcome"], ro))
    main = [p[0] for p in pairs]
    refo = [p[1] for p in pairs]
    keep = lambda o: _judge_keep_pilot(cfg, {"outcome": o})
    summary = {
        "source": str(path), "main_model": cfg.judge["model"], "ref_model": model, "n_sampled": len(items),
        "n_scored_by_both": len(pairs), "ref_errors": sum(1 for g in grades if g.get("error")),
        "multi": _rate([o["multi"] for o in main], [o["multi"] for o in refo]),
        "improved": _rate([o["improved"] for o in main], [o["improved"] for o in refo]),
        "keep": _rate([keep(o) for o in main], [keep(o) for o in refo]),
        "n_attempts_exact": sum(a["n_attempts"] == b["n_attempts"] for a, b in pairs) / max(1, len(pairs)),
        "first_score_spearman": float(spearmanr([o["first"] for o in main], [o["first"] for o in refo])[0])
        if len(pairs) > 2 else None,
        "last_score_spearman": float(spearmanr([o["last"] for o in main], [o["last"] for o in refo])[0])
        if len(pairs) > 2 else None,
        "ledger_total_usd": ref.spent,
    }
    d = cfg.run_dir / "judge_agreement"
    write_jsonl(d / "items.jsonl", out_rows)
    write_json(d / "summary.json", summary)
    return summary
