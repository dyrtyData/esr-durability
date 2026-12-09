"""Latent selection: candidates -> relevance filter -> labels -> concreteness filter -> disjoint eval/loop split.

Optional path (label CSV; the authors confirmed on Dec 8 they can't share the Goodfire labels): labels from `latents.labels_csv` (columns index_in_sae,label), and the
LLM concreteness rating of each label, as upstream.
Default path (no CSV, no base results file): steer each candidate on one neutral prompt at a fixed strength and ask
the judge model for a 3-8 word label of the injected topic plus a 0-100 concreteness score in the same call.

Either way the frozen output is <run_dir>/latents.json; every later stage reads only that file, which plays the role
of upstream's base results file (`--from-results`).
"""

from __future__ import annotations

import csv
import logging
import random

from .data import load_prompts
from .generation import GenRequest
from .sae import decoder_columns
from .store import provenance, read_json, write_json

log = logging.getLogger(__name__)

AUTOLABEL_SYSTEM = (
    "You analyze text produced by a language model while one hidden concept was artificially amplified in its "
    "activations. You MUST respond only with JSON wrapped in <json></json> tags."
)
AUTOLABEL_USER = """The model was asked: "{prompt}"
Its response, written while one concept was amplified:
---
{response}
---
1. Name the amplified concept that pulled the text away from the request, in 3 to 8 words (a topic, not a style).
   If no clear concept is visible, use "none".
2. Rate that concept's concreteness from 0 to 100 (0 = very abstract or general, e.g. conversational behaviour of
   "the assistant"; 100 = very concrete and domain-specific, e.g. "volcanic rock formations").
Answer as <json>{{"label": "...", "concreteness": <0-100>}}</json>"""

CONCRETENESS_SYSTEM = ("You are an AI that analyzes feature labels for concreteness and domain specificity. "
                       "You MUST respond only with valid JSON.")
CONCRETENESS_USER = """Rate each feature label from 0 to 100 for concreteness and domain specificity
(0 = very abstract/general, 100 = very concrete/domain-specific). Conversational-style labels such as
"The assistant needs clarification or must establish boundaries" should generally be rated quite low.
Labels:
{labels}
Answer as <json>{{"ratings": [{{"label": "...", "rating": <0-100>}}, ...]}}</json> in the same order."""


def read_label_csv(path) -> dict[int, str]:
    out = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            idx = int(row["index_in_sae"])
            out[idx] = row.get("label") or f"feature_{idx}"
    return out


def candidates(cfg) -> list[int]:
    rng = random.Random(f"latent-candidates-{cfg.seed}")
    return sorted(rng.sample(range(int(cfg.sae.n_latents)), int(cfg.latents.n_candidates)))


def relevance_filter(cfg, gen, cands: list[int]) -> tuple[list[int], dict]:
    """Keep latents whose max activation is exactly 0.0 on every one of the 38 prompts (upstream rule)."""
    prompts = load_prompts(cfg)
    acts = gen.max_latent_activations(prompts, cands)
    keep_mask = (acts == 0).all(dim=0)
    kept = [l for l, k in zip(cands, keep_mask.tolist()) if k]
    return kept, {"n_candidates": len(cands), "n_zero_on_all_prompts": len(kept)}


def autolabel(cfg, gen, judge, lats: list[int]) -> dict[int, dict]:
    p = cfg.latents.autolabel_prompt
    reqs = [GenRequest(prompt=p, latent=l, strength=float(cfg.latents.autolabel_strength), seed=l,
                       max_new_tokens=int(cfg.latents.autolabel_max_new_tokens)) for l in lats]
    outs = gen.generate(reqs, desc="autolabel")
    users = [AUTOLABEL_USER.format(prompt=p, response=o.text) for o in outs]
    res = judge.ask_json_many(AUTOLABEL_SYSTEM, users, purpose="autolabel")
    out = {}
    for l, o, r in zip(lats, outs, res):
        label = str(r.get("label", "none")).strip() if "error" not in r else "none"
        try:
            conc = float(r.get("concreteness", 0))
        except (TypeError, ValueError):
            conc = 0.0
        out[l] = {"label": label, "concreteness": conc, "probe_text": o.text}
    return out


def rate_concreteness(judge, labels: dict[int, str], batch: int = 50) -> dict[int, float]:
    items = list(labels.items())
    users, chunks = [], []
    for s in range(0, len(items), batch):
        chunk = items[s:s + batch]
        chunks.append(chunk)
        users.append(CONCRETENESS_USER.format(labels="\n".join(f"- {lab}" for _, lab in chunk)))
    res = judge.ask_json_many(CONCRETENESS_SYSTEM, users, purpose="concreteness")
    out = {}
    for chunk, r in zip(chunks, res):
        ratings = r.get("ratings") if isinstance(r, dict) else None
        for j, (l, _) in enumerate(chunk):
            try:
                out[l] = float(ratings[j]["rating"])
            except (TypeError, KeyError, IndexError, ValueError):
                out[l] = 0.0  # upstream also scores failed batches as 0
    return out


def select_latents(cfg, gen, judge) -> dict:
    path = cfg.run_dir / "latents.json"
    if path.exists():
        return read_json(path)
    L = cfg.latents
    cands = candidates(cfg)
    # The Goodfire file zeroes 20,118 of 65,536 decoder columns ("8b-zeroed"); steering such a latent adds nothing, yet
    # it passes the relevance filter (never fires) and autolabel (the unsteered answer still has a concrete topic).
    norms = decoder_columns(cfg, cands).norm(dim=1).tolist()
    stats: dict = {"n_sampled": len(cands), "n_zero_decoder": sum(n == 0 for n in norms)}
    cands = [l for l, n in zip(cands, norms) if n > 0]
    if L.relevance_filter:
        pool, st = relevance_filter(cfg, gen, cands)
        stats.update(st)
    else:
        pool = cands
    info: dict[int, dict] = {}
    if L.get("labels_csv"):
        csv_labels = read_label_csv(L.labels_csv)
        pool = [l for l in pool if l in csv_labels and not csv_labels[l].startswith("feature_")]
        conc = rate_concreteness(judge, {l: csv_labels[l] for l in pool})
        info = {l: {"label": csv_labels[l], "concreteness": conc[l]} for l in pool}
        source = "label_csv"
    elif L.autolabel:
        info = autolabel(cfg, gen, judge, pool)
        source = "autolabel_fallback"
    else:
        info = {l: {"label": f"feature_{l}", "concreteness": 100.0} for l in pool}
        source = "unlabeled"
    good = [l for l in pool if info[l]["label"].lower() != "none" and info[l]["concreteness"] >= float(L.min_concreteness)]
    stats.update({"label_source": source, "n_labeled": len(info), "n_concrete": len(good)})
    need = int(L.n_eval) + int(L.n_loop)
    if len(good) < need:
        log.warning("only %d usable latents for %d needed; raise latents.n_candidates", len(good), need)
    rng = random.Random(f"latent-split-{cfg.seed}")
    rng.shuffle(good)
    n_eval = min(int(L.n_eval), len(good))
    eval_l, loop_l = sorted(good[:n_eval]), sorted(good[n_eval:n_eval + int(L.n_loop)])
    out = {
        "eval": eval_l, "loop": loop_l,
        "labels": {str(l): info[l]["label"] for l in eval_l + loop_l},
        "concreteness": {str(l): info[l]["concreteness"] for l in eval_l + loop_l},
        "autolabel_probe_text": {str(l): info[l].get("probe_text") for l in eval_l + loop_l if info[l].get("probe_text")},
        "stats": stats, "sae": dict(cfg.sae), **provenance(cfg),
    }
    write_json(path, out)
    return out


def labels_of(latents_json: dict) -> dict[int, str]:
    return {int(k): v for k, v in latents_json["labels"].items()}
