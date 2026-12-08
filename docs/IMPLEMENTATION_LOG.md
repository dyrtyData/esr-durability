# Implementation Log

One entry per phase of the structure outline (`esr-durability-docs/planning/04-structure-outline-esr-durability-experiment.md`). Each entry records when the phase finished, its commits, decisions, deviations from the plan and blockers.

### Log entry — Phase 1: Codebase and environment (adopted from PR #1)
- **Completed:** 2026-12-07 (verified); code written 2026-12-05, before the Dec 7 kickoff
- **Commits:** `73b852a` (pipeline), `873a04e` (onboarding doc, `scripts/gpu_smoke.py`), `821cc9a` (README)
- **Decisions:**
  - Use PR #1's pipeline instead of the outline's scratch build (rationale: `planning/pr-review-and-alignment.md`)
  - Plain PyTorch LoRA in one environment, not Axolotl in two
  - HF transformers + forward hook for steering; the `vllm_interp` backend stays optional and untested
- **Blockers:** none
- **Notes:** `pytest` passes on CPU with the tiny fixtures and the mock judge. Nothing has run on the real model yet. Pre-kickoff scaffolding must be declared in the write-up.

### Log entry — Phase 2: Align PR #1 with the design (CPU)
- **Completed:** 2026-12-07 15:30 (code); this log written after
- **Commits:** `5425158` (control arm keeps only restarts; arms renamed), `92044dc` (1,500 samples per round, `k_min` top-up, `esr set-cutoff`, deviations table), `2d36d36` (B1/B2, equal k, `validate_round`, cache key, gate, round controls, estimate-cost, Python 3.12)
- **Decisions:**
  - B1: the random-restart arm's restart-only rule applies to steered samples only; unsteered samples follow the same rule in every arm. Ported by hand from `516c832` (cherry-pick conflicts with the arm renames)
  - B2: steered responses that never restart are dropped in both 30% arms (`kept_resisted` removed), per design D3
  - Equal k: both 30% arms top up to `k_min`; all arms of a round are built together, k = min(filtered correct restarts, random restarts), each 30% arm gets k + (600 − k) unsteered, `0pct` 600 unsteered. In round 1 the 30% arms train on identical unsteered data. `esr arm` removed; `esr round` takes `--arms`
  - Round evals include the unsteered control; gate adds base ESR < 2%
  - Generation cache key includes the adapter weights hash, so a retrained M0 never reuses old generations
  - `hackathon-submission` is the single branch; PR #1's branch is superseded
  - Python 3.12 everywhere (`.python-version`, `requires-python`)
- **Deviations from the plan:**
  - Round-1 random-restart − 0% is reported as an exposure contrast, not a clean one: `0pct`'s round-1 samples are not nested in the 30% plan
  - Top-up counts only kept restarts and never exceeds the 3× cap (the session doc's code counted every kept steered sample and could overshoot)
  - `set_filter_cutoff.py` uses single-attempt unsteered scores only and judges with the loop's nominal latent labels; the doc's "contrast 60 vs 80" was dropped
- **Blockers:** the control-arm commit `5425158` dropped all unsteered data from `30pct-random` (B1); found in review before any run, fixed in `2d36d36`
- **Notes:**
  - `pytest` → 13 passed on Python 3.12.13 (CPU), including `test_classify_arms` and `test_build_training_sets_equal_k`
  - `esr estimate-cost` at 1,500 samples: ≤ 40,425 judge calls ≈ $202, ≤ 18.2M generated tokens (needs sign-off)
  - CLI config overrides must come right after the command (`esr run-all loop.rounds=0 --skip-gate`)

### Log entry — Author answers applied (Dec 8)
- **Completed:** 2026-12-08
- **Source:** Alex McKenzie's reply to Diana (Dec 8)
- **Decisions:**
  - Steering layer 12 is settled: the published 8B runs used `steering_layer: 12`; the paper's Table 2 "19" is an error. We do not test both layers.
  - M0 stays on the 50pct file: the ~18.3% ESR figure is the 50% ratio (n = 1,006 steered responses). Nearby: 40pct → 14.1%, 60pct → 20.8%. Fig. 6 likely came from a larger set of runs. 60pct remains the fallback.
  - No 8B adapters or merged checkpoints exist any more: M0 is trained from the shipped file (already the plan).
  - The Goodfire l19 labels can't be shared: autolabel is the label path, not a fallback.
  - The authors ask for a citation and would like to see results and code.
- **Code changes:** config comments in `c1483d5`; README and `latents.py` docstring here. No behaviour change.
- **Notes:** their 18.3% was measured on the same 38 prompts the model trained on, at recalibrated strength; our M0 is evaluated on 10 held-out prompts at fixed strength, so a lower M0 ESR is expected and is not by itself a sign of a bug.
