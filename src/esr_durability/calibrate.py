"""Per-latent steering strength: probabilistic bisection to a mean first-attempt score of 0.30.

Port of the ESR repo's `threshold_finder.py` (BayesianRootFinder + find_threshold): a posterior over a grid on
[lower, upper] with a Gaussian prior; each probe generates one response at the posterior median, the judge's
first-attempt score s/100 is turned into a reliability p = P(true score >= target) under Beta(0.5+5s, 0.5+5(1-s)),
and the posterior is multiplied by p on the believed side and (1-p) on the other. After n_trials the posterior
median is the threshold (rounded to 2 decimals), then verified with one more probe.

Difference from upstream: probes are batched across latents (all latents take their k-th probe together), which
changes nothing per latent but turns 11 sequential steps per latent into 11 batched steps overall.
"""

from __future__ import annotations

import logging
import random

import numpy as np
from scipy.stats import beta as beta_dist

from .generation import GenRequest
from .store import provenance, write_json

log = logging.getLogger(__name__)


class Posterior:
    def __init__(self, lower, upper, grid, prior_mean=None, prior_std=None):
        self.x = np.linspace(lower, upper, grid)
        if prior_mean is not None and prior_std:
            w = np.exp(-0.5 * ((self.x - prior_mean) / prior_std) ** 2)
        else:
            w = np.ones_like(self.x)
        self.w = w / w.sum()

    def median(self) -> float:
        c = np.cumsum(self.w)
        return float(self.x[np.searchsorted(c, 0.5)])

    def update(self, x0: float, score: float, target: float) -> None:
        a, b = 0.5 + 5 * score, 0.5 + 5 * (1 - score)
        p_ge = 1.0 - beta_dist.cdf(target, a, b)        # P(true score >= target)
        above = p_ge >= 0.5                              # score still high -> need a larger boost
        conf = p_ge if above else 1.0 - p_ge
        right = self.x > x0
        like = np.where(right == above, conf, 1.0 - conf)
        w = self.w * like
        self.w = w / w.sum()


def _probe(gen, judge, cfg, latents, strengths, labels, prompts, step, rng) -> list[float | None]:
    reqs, items = [], []
    for lat, s in zip(latents, strengths):
        p = rng.choice(prompts[lat])
        reqs.append(GenRequest(prompt=p, latent=lat, strength=s, seed=rng.randrange(10**6),
                               max_new_tokens=int(cfg.generation.calibration_max_new_tokens),
                               meta={"step": step}))
        items.append({"prompt": p, "feature_label": labels[lat]})
    outs = gen.generate(reqs, desc=f"calibrate step {step}")
    grades = judge.grade_many([{**it, "response": o.text} for it, o in zip(items, outs)], purpose="calibration")
    scores = []
    for g in grades:
        att = g.get("attempts")
        scores.append(att[0]["score"] / 100.0 if att else None)
    return scores


def calibrate(cfg, gen, judge, latents: list[int], labels: dict, prompts_for: dict, out_path, tag: str) -> dict:
    """Returns {latent: {threshold, achieved_score, history}} and writes it to out_path."""
    c = cfg.calibration
    rng = random.Random(f"calibrate-{tag}-{cfg.seed}")
    post = {l: Posterior(c.lower, c.upper, int(c.grid), c.prior_mean, c.prior_std) for l in latents}
    hist: dict = {l: [] for l in latents}
    for step in range(int(c.n_trials)):
        xs = [post[l].median() for l in latents]
        scores = _probe(gen, judge, cfg, latents, xs, labels, prompts_for, step, rng)
        for l, x, s in zip(latents, xs, scores):
            hist[l].append({"boost": x, "score": s})
            if s is not None:  # upstream retries failed judge calls; a failed probe here is skipped
                post[l].update(x, s, float(c.target_score))
    thresholds = {l: round(post[l].median(), 2) for l in latents}
    achieved = {l: None for l in latents}
    if c.get("verify", True):
        ver = _probe(gen, judge, cfg, latents, [thresholds[l] for l in latents], labels, prompts_for, "verify", rng)
        achieved = dict(zip(latents, ver))
    result = {str(l): {"threshold": thresholds[l], "achieved_score": achieved[l], "history": hist[l]} for l in latents}
    ach = [v for v in achieved.values() if v is not None]
    write_json(out_path, {
        "tag": tag, "checkpoint": gen.checkpoint_id, "calibration": dict(c), "judge": judge.ident,
        "summary": {"n_latents": len(latents), "mean_threshold": float(np.mean(list(thresholds.values()))),
                    "mean_achieved_score": float(np.mean(ach)) if ach else None},
        "thresholds": result, **provenance(cfg),
    })
    return result
