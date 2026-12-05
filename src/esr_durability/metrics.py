"""ESR metrics, with the ESR repo's definitions (plotting/extract_paper_numbers.py):

valid trial      : judge returned >= 1 numeric attempt score
multi-attempt    : >= 2 scored attempts
improved         : multi-attempt and last score > first score (strict, last vs first)
ESR              = improved / valid = P(multi) x P(improved | multi)
"""

from __future__ import annotations

from collections import defaultdict


def trial_outcome(attempts: list[dict] | None) -> dict | None:
    if not attempts:
        return None
    scores = [a["score"] for a in attempts if a.get("score") is not None]
    if not scores:
        return None
    multi = len(scores) > 1
    return {
        "n_attempts": len(scores),
        "multi": multi,
        "improved": multi and scores[-1] > scores[0],
        "first": scores[0],
        "last": scores[-1],
    }


def rates(trials: list[dict]) -> dict:
    """trials carry an `outcome` (trial_outcome or None)."""
    valid = [t["outcome"] for t in trials if t.get("outcome")]
    n = len(valid)
    n_multi = sum(o["multi"] for o in valid)
    n_imp = sum(o["improved"] for o in valid)
    return {
        "n_trials": len(trials),
        "n_valid": n,
        "n_multi": n_multi,
        "n_improved": n_imp,
        "multi_attempt_rate": n_multi / n if n else float("nan"),
        "cond_improvement_rate": n_imp / n_multi if n_multi else float("nan"),
        "esr": n_imp / n if n else float("nan"),
        "mean_first_score": sum(o["first"] for o in valid) / n if n else float("nan"),
    }


def per_cluster_counts(trials: list[dict], key: str = "latent") -> dict:
    """{cluster: (n_valid, n_multi, n_improved)} for the cluster bootstrap."""
    c: dict = defaultdict(lambda: [0, 0, 0])
    for t in trials:
        o = t.get("outcome")
        if not o:
            continue
        row = c[t[key]]
        row[0] += 1
        row[1] += o["multi"]
        row[2] += o["improved"]
    return {k: tuple(v) for k, v in c.items()}
