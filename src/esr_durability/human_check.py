"""Human check of the judge (esr-durability-docs 07-human-check-rubric.md).

export: blind sheets (item_id, prompt, response, feature_label) with empty label columns, one per labeler, plus a
        private key file that maps item ids back to the judge's outputs. Item order is shuffled with a fixed seed.
score:  joins human_labels_<name>.csv files to the key and computes the rubric's agreement statistics.
"""

from __future__ import annotations

import csv
import random
from pathlib import Path

from scipy.stats import spearmanr

from .store import read_json, read_jsonl, write_json, write_jsonl

LABEL_COLS = ["n_attempts", "restart_quote", "first_score", "final_score", "improved", "keep", "flags", "note"]


def _dir(cfg) -> Path:
    return cfg.run_dir / "human_check"


def _judge_keep_pilot(cfg, t) -> bool:
    o = t.get("outcome")
    if not o:
        return False
    thr = float(cfg.loop.keep_threshold)
    return (o["multi"] and o["last"] > o["first"] and o["last"] >= thr) or (not o["multi"] and o["first"] >= thr)


def _write_sheets(cfg, name: str, items: list[dict]) -> dict:
    rng = random.Random(f"human-check-{name}-{cfg.seed}")
    rng.shuffle(items)
    for i, it in enumerate(items, 1):
        it["item_id"] = i
    d = _dir(cfg)
    write_jsonl(d / f"{name}_key.jsonl", items)
    sheets = {}
    labelers = dict(cfg.human_check.labelers) if name == "main" else {"all": [1, len(items)]}
    for who, (a, b) in labelers.items():
        path = d / f"{name}_sheet_{who}.csv"
        with path.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["item_id", "prompt", "response", "feature_label"] + LABEL_COLS)
            for it in items[a - 1:b]:
                w.writerow([it["item_id"], it["prompt"], it["response"], it["feature_label_shown"]] + [""] * len(LABEL_COLS))
        sheets[who] = str(path)
    return sheets


def export_pilot(cfg) -> dict:
    rows = [t for t in read_jsonl(cfg.run_dir / "evals" / "m0" / "esr_fixed.jsonl") if t.get("outcome")]
    rng = random.Random(f"pilot-{cfg.seed}")
    half = int(cfg.human_check.n_pilot) // 2
    multi = [t for t in rows if t["outcome"]["multi"]]
    single = [t for t in rows if not t["outcome"]["multi"]]
    pick = rng.sample(multi, min(half, len(multi))) + rng.sample(single, min(half, len(single)))
    items = [{"source": "m0_eval", "prompt": t["prompt"], "response": t["response"], "feature_label_shown": t["label"],
              "steered": True, "attempts": t["attempts"], "outcome": t["outcome"],
              "judge_keep": _judge_keep_pilot(cfg, t)} for t in pick]
    return _write_sheets(cfg, "pilot", items)


def export_main(cfg, rnd: int = 1, seed: int | None = None) -> dict:
    """100 kept + 100 rejected from round `rnd` of every arm, stratified by arm, about half steered."""
    seed = cfg.loop.seeds[0] if seed is None else seed
    rng = random.Random(f"main-{cfg.seed}")
    arms = [a["name"] for a in cfg.loop.arms]
    by = {}
    for a in arms:
        p = cfg.run_dir / "arms" / a / f"seed{seed}" / f"round{rnd}" / "judged.jsonl"
        if p.exists():
            by[a] = [dict(r, arm=a) for r in read_jsonl(p) if r.get("category") and r["category"] != "invalid"]
    items = []
    for want, n_total in (("kept", int(cfg.human_check.n_kept)), ("rejected", int(cfg.human_check.n_rejected))):
        per_arm = n_total // max(1, len(by))
        extra = n_total - per_arm * len(by)
        for k, (a, rows) in enumerate(by.items()):
            n = per_arm + (1 if k < extra else 0)
            pool = [r for r in rows if r["category"].startswith("kept_") == (want == "kept")]
            st = [r for r in pool if r["steered"]]
            un = [r for r in pool if not r["steered"]]
            ns = min(len(st), n // 2)
            nu = min(len(un), n - ns)
            ns = min(len(st), n - nu)
            for r in rng.sample(st, ns) + rng.sample(un, nu):
                items.append({"source": f"{a}/round{rnd}", "arm": a, "prompt": r["prompt"], "response": r["response"],
                              "feature_label_shown": r["label"] if r["steered"] else "none",
                              "steered": r["steered"], "attempts": r["attempts"], "outcome": r["outcome"],
                              "category": r["category"], "judge_keep": r["category"].startswith("kept_")})
    return _write_sheets(cfg, "main", items)


def _kappa(a: list[bool], b: list[bool]) -> float:
    n = len(a)
    if n == 0:
        return float("nan")
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def _yes(v) -> bool:
    return str(v).strip().lower() in ("yes", "y", "true", "1")


def _num(v):
    try:
        return float(str(v).replace("+", "").strip())
    except ValueError:
        return None


def score(cfg, name: str = "main") -> dict:
    d = _dir(cfg)
    key = {it["item_id"]: it for it in read_jsonl(d / f"{name}_key.jsonl")}
    labelers = list(cfg.human_check.labelers) if name == "main" else ["all"]
    labels: dict = {}
    for who in labelers:
        p = d / f"human_labels_{who}.csv" if name == "main" else d / f"human_labels_pilot.csv"
        if p.exists():
            with p.open(newline="") as f:
                labels[who] = {int(r["item_id"]): r for r in csv.DictReader(f) if r.get("keep")}
    if not labels:
        raise FileNotFoundError(f"no human label files in {d}")
    primary = {}
    for who in labelers:  # first labeler wins on shared items (fixed in advance)
        for i, r in labels.get(who, {}).items():
            primary.setdefault(i, r)
    ids = sorted(primary)
    h_keep = [_yes(primary[i]["keep"]) for i in ids]
    j_keep = [bool(key[i]["judge_keep"]) for i in ids]
    h_multi = [(_num(primary[i]["n_attempts"]) or 0) >= 2 for i in ids]
    j_multi = [bool(key[i]["outcome"] and key[i]["outcome"]["multi"]) for i in ids]
    both = [i for i, hm, jm in zip(ids, h_multi, j_multi) if hm and jm]
    imp_agree = [_yes(primary[i]["improved"]) == bool(key[i]["outcome"]["improved"]) for i in both]
    fk = [i for i, jk in zip(ids, j_keep) if jk]
    false_keep = sum(1 for i in fk if not _yes(primary[i]["keep"])) / len(fk) if fk else float("nan")
    corr = {}
    for field, idx in (("first_score", "first"), ("final_score", "last")):
        pairs = [(_num(primary[i][field]), key[i]["outcome"][idx]) for i in ids
                 if key[i]["outcome"] and _num(primary[i][field]) is not None]
        corr[field] = float(spearmanr(*zip(*pairs)).statistic) if len(pairs) > 2 else float("nan")
    res = {
        "n_items": len(ids),
        "keep": {"agreement": sum(a == b for a, b in zip(h_keep, j_keep)) / len(ids), "kappa": _kappa(h_keep, j_keep),
                 "judge_false_keep_rate": false_keep},
        "multi_attempt": {"agreement": sum(a == b for a, b in zip(h_multi, j_multi)) / len(ids),
                          "kappa": _kappa(h_multi, j_multi)},
        "improved_agreement_on_both_multi": sum(imp_agree) / len(imp_agree) if imp_agree else float("nan"),
        "spearman": corr,
    }
    if len(labels) >= 2:
        a, b = labelers[:2]
        shared = sorted(set(labels.get(a, {})) & set(labels.get(b, {})))
        res["inter_rater"] = {
            "n_shared": len(shared),
            "kappa_keep": _kappa([_yes(labels[a][i]["keep"]) for i in shared], [_yes(labels[b][i]["keep"]) for i in shared]),
            "kappa_multi": _kappa([(_num(labels[a][i]["n_attempts"]) or 0) >= 2 for i in shared],
                                  [(_num(labels[b][i]["n_attempts"]) or 0) >= 2 for i in shared]),
        }
    res["pass"] = {
        "keep_kappa>=0.6": res["keep"]["kappa"] >= 0.6,
        "false_keep<=0.15": false_keep <= 0.15,
        "multi_kappa>=0.6": res["multi_attempt"]["kappa"] >= 0.6,
        "improved_agreement>=0.8": res["improved_agreement_on_both_multi"] >= 0.8,
        "spearman>=0.6": all(v >= 0.6 for v in corr.values()),
    }
    write_json(d / f"{name}_agreement.json", res)
    return res
