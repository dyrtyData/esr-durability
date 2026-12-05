"""Judge-call and GPU-time estimate from a config, before spending anything."""

from __future__ import annotations


def estimate(cfg, usd_per_call: float = 0.005) -> dict:
    L, E, C, Lp = cfg.latents, cfg.eval, cfg.calibration, cfg.loop
    n_eval_prompts = int(cfg.data.n_eval_prompts)
    per_eval = int(L.n_eval) * n_eval_prompts
    calib_per_latent = int(C.n_trials) + (1 if C.get("verify", True) else 0)
    n_arms = len(Lp.arms) * len(Lp.seeds)
    rounds = int(Lp.rounds)
    items = {
        "latent_labels": 0 if L.get("labels_csv") else int(L.n_candidates) // 2,  # ~half survive relevance filter
        "calibrate_m0": (int(L.n_eval) + int(L.n_loop)) * calib_per_latent,
        "esr_fixed_evals": per_eval * (2 + n_arms * rounds),
        "unsteered_controls": int(E.unsteered_control_trials) * 2,
        "loop_filter": int(Lp.samples_per_round) * n_arms * rounds,
        "recalibrated_finals": n_arms * (int(L.n_eval) * calib_per_latent + per_eval)
        if "final" in C.recalibrate_at else 0,
    }
    total = sum(items.values())
    return {"calls": items, "total_calls": total, "usd_per_call": usd_per_call, "total_usd": round(total * usd_per_call, 2)}
