"""Results -> summary tables, preregistered endpoints, the three deliverable figures, and a cost summary.

`esr analyze --config ...` reads only stored files under <run_dir> (evals/, arms/, judge_ledger.jsonl), so every
chart regenerates from results with one command and no GPU or API access.
"""

from __future__ import annotations

import csv
import json
import logging
import textwrap
from collections import defaultdict
from pathlib import Path

from .metrics import per_cluster_counts
from .stats import paired_cluster_bootstrap, paired_item_bootstrap
from .store import provenance, read_json, read_jsonl, write_json

log = logging.getLogger(__name__)

# Reference categorical palette slots 1-4 in fixed order (validated adjacent-pair; markers + direct labels added as
# secondary encoding). Base/M0 references are neutral gray.
ARM_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
ARM_MARKERS = ["o", "s", "^", "D"]
NEUTRAL = "#6b6b6b"
TEXT = "#1f1f1f"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
ARM_TITLES = {"0pct": "0% steered", "10pct-filtered": "10% steered", "30pct-filtered": "30% steered, filtered",
              "30pct-random": "30% steered, random-restart"}


def _load(cfg):
    ev = cfg.run_dir / "evals"
    out = {}
    if not ev.exists():
        return out
    for d in sorted(ev.iterdir()):
        rec = {}
        for name in ("esr_fixed", "esr_recal", "unsteered_control", "gsm8k"):
            p = d / f"{name}.summary.json"
            if p.exists():
                rec[name] = read_json(p)
        out[d.name] = rec
    return out


def _clusters(cfg, ckpt, mode="esr_fixed"):
    p = cfg.run_dir / "evals" / ckpt / f"{mode}.jsonl"
    return per_cluster_counts(read_jsonl(p)) if p.exists() else None


def _items(cfg, ckpt):
    p = cfg.run_dir / "evals" / ckpt / "gsm8k.items.json"
    return read_json(p) if p.exists() else None


def _ci(summary, metric):
    b = summary.get("bootstrap", {}).get(metric, {})
    return b.get("point", summary.get(metric)), b.get("lo"), b.get("hi")


def summary_table(cfg, data) -> list[dict]:
    rows = []
    for ckpt, rec in data.items():
        arm, seed, rnd = (ckpt, None, 0) if ckpt in ("base", "m0") else (
            ckpt.rsplit("-", 2)[0], int(ckpt.rsplit("-", 2)[1][1:]), int(ckpt.rsplit("-", 2)[2][1:]))
        row = {"checkpoint": ckpt, "arm": arm, "seed": seed, "round": rnd}
        for mode in ("esr_fixed", "esr_recal"):
            if mode in rec:
                for m in ("esr", "multi_attempt_rate", "cond_improvement_rate"):
                    p, lo, hi = _ci(rec[mode], m)
                    row[f"{mode}.{m}"], row[f"{mode}.{m}.lo"], row[f"{mode}.{m}.hi"] = p, lo, hi
                row[f"{mode}.n_valid"] = rec[mode]["n_valid"]
        if "unsteered_control" in rec:
            row["unsteered.n_multi"] = rec["unsteered_control"]["n_multi"]
        if "gsm8k" in rec:
            g = rec["gsm8k"]
            row["gsm8k.acc"], (row["gsm8k.lo"], row["gsm8k.hi"]) = g["accuracy"], g["wilson"]
        rows.append(row)
    return rows


def endpoints(cfg, n=10000) -> dict:
    R = int(cfg.loop.rounds)
    out: dict = {"esr_final_vs_m0": {}, "gsm8k_final_vs_m0": {}, "between_arms": {}, "round1_filter_contrast": {}}
    m0c, m0i = _clusters(cfg, "m0"), _items(cfg, "m0")
    for seed in cfg.loop.seeds:
        final = {a["name"]: f"{a['name']}-s{seed}-r{R}" for a in cfg.loop.arms}
        fc = {a: _clusters(cfg, c) for a, c in final.items()}
        for a, c in final.items():
            if m0c and fc[a]:
                out["esr_final_vs_m0"][c] = paired_cluster_bootstrap(m0c, fc[a], n, seed=int(cfg.seed))
            fi = _items(cfg, c)
            if m0i and fi:
                out["gsm8k_final_vs_m0"][c] = paired_item_bootstrap(m0i, fi, n, seed=int(cfg.seed))
        for a, b in (("0pct", "30pct-filtered"), ("30pct-random", "30pct-filtered"), ("0pct", "10pct-filtered")):
            if fc.get(a) and fc.get(b):
                out["between_arms"][f"{b}-minus-{a}-s{seed}-r{R}"] = paired_cluster_bootstrap(
                    fc[a], fc[b], n, seed=int(cfg.seed))
        # Clean one-round filter test: both 30% arms sample from M0 with a shared plan, identical unsteered
        # training data and equal k, so they differ only in restart correctness.
        r1 = {a: _clusters(cfg, f"{a}-s{seed}-r1") for a in ("30pct-filtered", "30pct-random")}
        if all(r1.values()):
            out["round1_filter_contrast"][f"30pct-filtered-minus-30pct-random-s{seed}-r1"] = paired_cluster_bootstrap(
                r1["30pct-random"], r1["30pct-filtered"], n, seed=int(cfg.seed))
    return out


def loop_yields(cfg) -> list[dict]:
    rows = []
    for p in sorted((cfg.run_dir / "arms").glob("*/seed*/round*/train_stats.json")):
        s = read_json(p)
        s.pop("kept_row_indices", None)
        rows.append(s)
    return rows


def cost_summary(cfg) -> dict:
    p = cfg.run_dir / "judge_ledger.jsonl"
    if not p.exists():
        return {"total_usd": 0.0, "calls": 0}
    by = defaultdict(lambda: {"calls": 0, "usd": 0.0, "input_tokens": 0, "output_tokens": 0})
    for r in read_jsonl(p):
        b = by[r.get("purpose", "?")]
        b["calls"] += 1
        b["usd"] += r.get("cost_usd") or 0
        b["input_tokens"] += r.get("input_tokens") or 0
        b["output_tokens"] += r.get("output_tokens") or 0
    return {"total_usd": sum(v["usd"] for v in by.values()), "calls": sum(v["calls"] for v in by.values()),
            "by_purpose": dict(by)}


# --- figures ---------------------------------------------------------------------------------------------------------

def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(AXIS)
    ax.tick_params(colors=TEXT, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def fig_trajectories(cfg, data, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    metrics = [("esr", "ESR"), ("multi_attempt_rate", "Multi-attempt rate"),
               ("cond_improvement_rate", "Conditional improvement")]
    R = int(cfg.loop.rounds)
    seed = cfg.loop.seeds[0]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharex=True)
    for ax, (m, title) in zip(axes, metrics):
        _style(ax)
        if "base" in data and "esr_fixed" in data["base"]:
            ax.axhline(_ci(data["base"]["esr_fixed"], m)[0], color=NEUTRAL, linestyle="--", linewidth=1.2)
            ax.annotate("base model", xy=(R + 0.05, _ci(data["base"]["esr_fixed"], m)[0]), fontsize=8, color=TEXT,
                        va="center")
        for k, arm in enumerate(cfg.loop.arms):
            xs, ys, lo, hi = [], [], [], []
            for r in range(0, R + 1):
                c = "m0" if r == 0 else f"{arm['name']}-s{seed}-r{r}"
                if c in data and "esr_fixed" in data[c]:
                    p, l, h = _ci(data[c]["esr_fixed"], m)
                    xs.append(r + (k - 1) * 0.06)
                    ys.append(p)
                    lo.append(p - l if l is not None else 0)
                    hi.append(h - p if h is not None else 0)
            if not xs:
                continue
            col = ARM_COLORS[k % len(ARM_COLORS)]
            ax.errorbar(xs, ys, yerr=[lo, hi], color=col, marker=ARM_MARKERS[k % 4], markersize=7, linewidth=2,
                        capsize=0, elinewidth=1.2, markeredgecolor="white", markeredgewidth=1.5,
                        label=ARM_TITLES.get(arm["name"], arm["name"]))
            if m == "esr":
                ax.annotate(ARM_TITLES.get(arm["name"], arm["name"]), xy=(xs[-1] + 0.08, ys[-1]), fontsize=8,
                            color=TEXT, va="center")
        ax.set_title(title, fontsize=11, color=TEXT, loc="left")
        ax.set_xticks(range(0, R + 1), ["M0"] + [f"R{r}" for r in range(1, R + 1)])
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=None))
        ax.set_ylim(bottom=0)
        ax.set_xlim(-0.3, R + 0.9)
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle("ESR across self-training rounds (fixed steering strength, 95% CI clustered by latent)",
                 fontsize=12, color=TEXT, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def fig_tradeoff(cfg, data, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    R, seed = int(cfg.loop.rounds), cfg.loop.seeds[0]
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    _style(ax)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    pts = [("base", "base model", NEUTRAL, "X"), ("m0", "M0", NEUTRAL, "P")]
    pts += [(f"{a['name']}-s{seed}-r{R}", ARM_TITLES.get(a["name"], a["name"]) + f" (R{R})",
             ARM_COLORS[k % 4], ARM_MARKERS[k % 4]) for k, a in enumerate(cfg.loop.arms)]
    for c, lab, col, mk in pts:
        rec = data.get(c, {})
        if "esr_fixed" not in rec or "gsm8k" not in rec:
            continue
        e, el, eh = _ci(rec["esr_fixed"], "esr")
        g = rec["gsm8k"]
        ax.errorbar([g["accuracy"]], [e], xerr=[[g["accuracy"] - g["wilson"][0]], [g["wilson"][1] - g["accuracy"]]],
                    yerr=[[e - el], [eh - e]], color=col, marker=mk, markersize=9, elinewidth=1.2, capsize=0,
                    markeredgecolor="white", markeredgewidth=1.5, linestyle="none", label=lab)
    n_items = next((data[c]["gsm8k"]["n"] for c, *_ in pts if "gsm8k" in data.get(c, {})), None)
    ax.set_xlabel(f"GSM8K accuracy ({n_items:,} test items)" if n_items else "GSM8K accuracy", color=TEXT)
    ax.set_ylabel("ESR (fixed strength)", color=TEXT)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=None))
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=None))
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.set_title("Final ESR vs clean accuracy", fontsize=12, color=TEXT, loc="left")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def transcript_pair(cfg, out: Path) -> dict | None:
    """Same (latent, prompt, seed) under M0 and under each arm's final checkpoint. Picks the first triple (sorted)
    where M0 recovered (improved) and the 0% arm's final checkpoint did not; falls back to any M0 recovery.
    `analysis.transcript_pair: {latent, prompt}` in the config pins a hand-picked trial instead."""
    R, seed = int(cfg.loop.rounds), cfg.loop.seeds[0]
    m0p = cfg.run_dir / "evals" / "m0" / "esr_fixed.jsonl"
    if not m0p.exists():
        return None
    key = lambda t: (t["latent"], t["prompt"], t["seed"])
    m0 = {key(t): t for t in read_jsonl(m0p)}
    finals = {}
    for a in cfg.loop.arms:
        p = cfg.run_dir / "evals" / f"{a['name']}-s{seed}-r{R}" / "esr_fixed.jsonl"
        if p.exists():
            finals[a["name"]] = {key(t): t for t in read_jsonl(p)}
    rec = sorted(k for k, t in m0.items() if t.get("outcome") and t["outcome"]["improved"])
    if not rec:
        return None
    pick = next((k for k in rec if "0pct" in finals and k in finals["0pct"]
                 and not (finals["0pct"][k].get("outcome") or {}).get("improved")), rec[0])
    pinned = (cfg.get("analysis") or {}).get("transcript_pair")
    if pinned:
        pick = next(k for k in sorted(m0) if k[0] == pinned["latent"] and k[1] == pinned["prompt"])
    lines = [f"# Transcript pair\n", f"- latent `{pick[0]}` ({m0[pick]['label']}), strength {m0[pick]['strength']}",
             f"- prompt: {pick[1]}", f"- seed: {pick[2]}\n"]
    chosen = {"m0": m0[pick], **{a: f[pick] for a, f in finals.items() if pick in f}}
    for name, t in chosen.items():
        o = t.get("outcome") or {}
        lines += [f"## {name}", f"attempts: {o.get('n_attempts')}, first {o.get('first')}, last {o.get('last')}, "
                  f"improved: {o.get('improved')}\n", "```text", t["response"].strip(), "```\n"]
    out.write_text("\n".join(lines))
    fig_transcript_pair(cfg, pick, chosen, out.with_suffix(".png"))
    return {"triple": list(pick)}


def _wrap(text: str, width: int) -> list[str]:
    return [w for line in text.splitlines() for w in (textwrap.wrap(line, width) or [""])]


def fig_transcript_pair(cfg, pick, chosen: dict, out: Path, width: int = 44, head: int = 10, tail: int = 14) -> None:
    """The same steered trial under M0 and each arm's final checkpoint, side by side; the restart (from the judge's
    second attempt, located with `restart_boundary`) on a highlighted background. Long answers are cut."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    from .segments import restart_boundary

    R = int(cfg.loop.rounds)
    fig, axes = plt.subplots(1, len(chosen), figsize=(4.2 * len(chosen), 7.5), squeeze=False)
    line_h = 0.95 / (head + tail + 4)
    for ax, (name, t) in zip(axes[0], chosen.items()):
        ax.axis("off")
        o = t.get("outcome") or {}
        b = restart_boundary(t["response"], t.get("attempts") or [])
        pre = _wrap(t["response"][:b] if b else t["response"], width)
        post = _wrap(t["response"][b:], width) if b else []
        if post:
            shown = pre if len(pre) <= head else pre[:3] + [f"[... {len(pre) - head + 1} lines ...]"] + pre[-(head - 4):]
            hl = post[:tail] + ([f"[... {len(post) - tail} more lines]"] if len(post) > tail else [])
        else:
            n = head + tail
            shown, hl = pre[:n] + ([f"[... {len(pre) - n} more lines]"] if len(pre) > n else []), []
        title = "M0" if name == "m0" else f"{ARM_TITLES.get(name, name)} (R{R})"
        ax.text(0, 1, title, fontsize=10, fontweight="bold", color=TEXT, va="top", transform=ax.transAxes)
        ax.text(0, 0.965, f"attempts {o.get('n_attempts')}, score {o.get('first')} \u2192 {o.get('last')}"
                f"{', improved' if o.get('improved') else ''}", fontsize=8, color=NEUTRAL, va="top",
                transform=ax.transAxes)
        y = 0.92
        if hl:
            # va="top" text sits in the upper part of its line slot, so the box is raised by a fraction of a line.
            ax.add_patch(Rectangle((-0.01, y - (len(shown) + len(hl) - 0.3) * line_h), 1.02, len(hl) * line_h,
                                   transform=ax.transAxes, color="#fde9b8", zorder=0))
        for i, line in enumerate(shown + hl):
            ax.text(0, y - i * line_h, line, fontsize=6.5, family="monospace", va="top", transform=ax.transAxes,
                    color=TEXT if i < len(shown) else "#8a4b00")
    m = next(iter(chosen.values()))
    fig.suptitle(f"\"{pick[1]}\"  steered toward latent {pick[0]} ({m['label']}), strength {m['strength']}; "
                 "restart highlighted", fontsize=10, color=TEXT, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def analyze(cfg) -> dict:
    source = provenance(cfg)  # capture the input tree before replacing tracked outputs
    data = _load(cfg)
    res_dir = cfg.run_dir / "results"
    fig_dir = cfg.run_dir / "figures"
    res_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    table = summary_table(cfg, data)
    ends = endpoints(cfg, int(cfg.bootstrap.n_resamples))
    for row in table:
        c = ends["round1_filter_contrast"].get(f"30pct-filtered-minus-30pct-random-s{row['seed']}-r1")
        if row["arm"] == "30pct-filtered" and row["round"] == 1 and c:
            for m in ("esr", "multi_attempt_rate", "cond_improvement_rate"):
                for f in ("diff", "lo", "hi"):
                    row[f"filter_minus_random_r1.{m}" + ("" if f == "diff" else f".{f}")] = c[m][f]
    if table:
        keys = sorted({k for r in table for k in r}, key=lambda k: (k not in ("checkpoint", "arm", "seed", "round"), k))
        with (res_dir / "summary.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(table)
    out = {"table": table, "endpoints": ends, "loop_yields": loop_yields(cfg),
           "judge_cost": cost_summary(cfg), **source}
    if any("esr_fixed" in r for r in data.values()):
        fig_trajectories(cfg, data, fig_dir / "fig1_esr_trajectories.png")
        fig_tradeoff(cfg, data, fig_dir / "fig2_esr_vs_gsm8k.png")
        out["transcript_pair"] = transcript_pair(cfg, fig_dir / "fig3_transcript_pair.md")
    write_json(res_dir / "summary.json", out)
    return out
