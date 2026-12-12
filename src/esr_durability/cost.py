"""Judge-call and GPU-time estimate from a config, before spending anything."""

from __future__ import annotations


def estimate(cfg, usd_per_call: float = 0.005, tokens_per_s: float | None = None) -> dict:
    """tokens_per_s: measured generation throughput (gpu_smoke.py check 4 reports it). Gives a generation-only GPU-hour
    projection; training and GSM8K come on top."""
    L, E, C, Lp, G = cfg.latents, cfg.eval, cfg.calibration, cfg.loop, cfg.generation
    n_eval_prompts = int(cfg.data.n_eval_prompts)
    per_eval = int(L.n_eval) * n_eval_prompts
    calib_per_latent = int(C.n_trials) + (1 if C.get("verify", True) else 0)
    n_arms = len(Lp.arms) * len(Lp.seeds)
    n_steered_arms = sum(1 for a in Lp.arms if float(a["steered_share"]) > 0) * len(Lp.seeds)
    rounds = int(Lp.rounds)
    planned_steered = max((round(float(a["steered_share"]) * int(Lp.samples_per_round)) for a in Lp.arms), default=0)
    items = {
        "latent_labels": 0 if L.get("labels_csv") else int(L.n_candidates) // 2,  # ~half survive relevance filter
        "calibrate_m0": (int(L.n_eval) + int(L.n_loop)) * calib_per_latent,
        "esr_fixed_evals": per_eval * (2 + n_arms * rounds),
        "unsteered_controls": int(E.unsteered_control_trials) * (2 + n_arms * rounds),
        "loop_filter": int(Lp.samples_per_round) * n_arms * rounds,
        "loop_topup_max": int(planned_steered * (float(Lp.topup_cap) - 1)) * n_steered_arms * rounds,
        "recalibrated_finals": n_arms * (int(L.n_eval) * calib_per_latent + per_eval)
        if "final" in C.recalibrate_at else 0,
    }
    total = sum(items.values())
    out = {"calls": items, "total_calls": total, "usd_per_call": usd_per_call, "total_usd": round(total * usd_per_call, 2)}
    # every judge call grades one generation; calibration probes and latent labels use shorter generations
    short = items["calibrate_m0"] + items["recalibrated_finals"]
    tokens = (total - short - items["latent_labels"]) * int(G.max_new_tokens) + short * int(G.calibration_max_new_tokens)
    out["generation_tokens_upper"] = tokens  # every generation running to max_new_tokens
    if tokens_per_s:
        out["generation_gpu_hours_upper"] = round(tokens / tokens_per_s / 3600, 1)
    return out
