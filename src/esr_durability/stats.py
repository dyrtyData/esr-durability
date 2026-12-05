"""Uncertainty: bootstrap clustered by latent (10,000 resamples), paired between checkpoints, plus Wilson intervals."""

from __future__ import annotations

import math

import numpy as np

METRICS = ("multi_attempt_rate", "cond_improvement_rate", "esr")


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (centre - half, centre + half)


def _rates_from(counts: np.ndarray) -> dict:
    """counts: [..., 3] summed (n_valid, n_multi, n_improved)."""
    n, m, i = counts[..., 0], counts[..., 1], counts[..., 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        return {"multi_attempt_rate": m / n, "cond_improvement_rate": i / m, "esr": i / n}


def cluster_bootstrap(clusters: dict, n_resamples: int = 10000, seed: int = 0) -> dict:
    """clusters: {latent: (n_valid, n_multi, n_improved)} -> {metric: {point, lo, hi}}."""
    keys = sorted(clusters)
    arr = np.array([clusters[k] for k in keys], dtype=float)
    point = _rates_from(arr.sum(0))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(keys), size=(n_resamples, len(keys)))
    boot = _rates_from(arr[idx].sum(1))
    out = {}
    for m in METRICS:
        vals = boot[m][~np.isnan(boot[m])]
        lo, hi = (np.percentile(vals, [2.5, 97.5]) if len(vals) else (float("nan"), float("nan")))
        out[m] = {"point": float(point[m]), "lo": float(lo), "hi": float(hi)}
    return out


def paired_cluster_bootstrap(a: dict, b: dict, n_resamples: int = 10000, seed: int = 0) -> dict:
    """Difference b - a over shared latents, resampling latents jointly. Returns {metric: {diff, lo, hi, p_two_sided}}."""
    keys = sorted(set(a) & set(b))
    A = np.array([a[k] for k in keys], dtype=float)
    B = np.array([b[k] for k in keys], dtype=float)
    pa, pb = _rates_from(A.sum(0)), _rates_from(B.sum(0))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(keys), size=(n_resamples, len(keys)))
    ba, bb = _rates_from(A[idx].sum(1)), _rates_from(B[idx].sum(1))
    out = {"n_shared_latents": len(keys)}
    for m in METRICS:
        d = bb[m] - ba[m]
        d = d[~np.isnan(d)]
        if not len(d):
            out[m] = {"diff": float("nan"), "lo": float("nan"), "hi": float("nan"), "p_two_sided": float("nan")}
            continue
        lo, hi = np.percentile(d, [2.5, 97.5])
        p = 2 * min((d <= 0).mean(), (d >= 0).mean())
        out[m] = {"diff": float(pb[m] - pa[m]), "lo": float(lo), "hi": float(hi), "p_two_sided": float(min(1.0, p))}
    return out


def paired_item_bootstrap(a: dict, b: dict, n_resamples: int = 10000, seed: int = 0) -> dict:
    """GSM8K: a, b = {item_id: 0/1}. Difference in accuracy b - a over shared items."""
    keys = sorted(set(a) & set(b))
    A = np.array([a[k] for k in keys], dtype=float)
    B = np.array([b[k] for k in keys], dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(keys), size=(n_resamples, len(keys)))
    d = B[idx].mean(1) - A[idx].mean(1)
    lo, hi = np.percentile(d, [2.5, 97.5])
    return {"diff": float(B.mean() - A.mean()), "lo": float(lo), "hi": float(hi), "n": len(keys)}
