# Implementation Log

One entry per phase of the structure outline (`esr-durability-docs/planning/04-structure-outline-esr-durability-experiment.md`). Each entry records when the phase finished, its commits, decisions, deviations from the plan and blockers.

### Log entry — Phase 7: write-up and PDF (2026-12-12 14:09 UTC)
- **Baseline:** `559b348`; frozen results `fc9f0b5`, analysis source `7a26f62`. No new runs. Appendix C traces 13 design decisions to the outline, phase records and commits. PR #1 scaffolding and planning are separated from hackathon work.
- **Evidence:** checked eight checkpoint rows and chart inputs (fixed ESR, both components and intervals, GSM8K and Wilson bounds), paired endpoint values and six training summaries. Aggregate yields omit `kept_row_indices`; all shared fields agree. Figure 3 uses the pinned trial and scores in `fig3_transcript_pair.md`, not aggregate rates. Judge checks and early cutoff counts come from the Phase 4, pilot and Phase 5 records.
- **Corrections:** Random R2 had 0 restarts among 99 valid unsteered answers (100 attempted), qualifying the Phase 5 shorthand. Four of 205 preliminary restarts reached 80, not necessarily the full improvement rule. The paired round-1 filter CI includes zero; the cumulative result is not a replication. Sensitivity estimates distinguish independent M0-like precision from the paired interval.
- **Build from repo root:** `pandoc -t html5 --wrap=none RESULTS.md | DYLD_FALLBACK_LIBRARY_PATH=/opt/homebrew/lib uv run --no-project --with weasyprint==70.0 weasyprint -e utf-8 -s docs/results.css - RESULTS.pdf` (Pandoc 3.7.0.2; Homebrew Pango, no TeX). Poppler rendered all pages; checked section boundaries, UTF-8 text and exact embedded RGB equality for all three frozen PNGs. Zoom for transcript detail.
- **Outline handoff:**
  - [x] `RESULTS.md` main text two pages; `RESULTS.pdf` renders, A/B on page 3 and C on page 4.
  - [x] Appendix C: original design, actual run, reasons and full-resource priorities.
- **Verification:** 19 CPU tests passed. Rebuilt `figures/` with `esr analyze loop.rounds=2 run_dir=<scratch>` from copies of the committed eval and arm directories overlaid with the frozen raw trials. `diff -qr` found no differences. No judge ledger in scratch; cost figures come from the committed summary only.
- **Open:** human review, submission and release tag.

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

### Log entry — Phase 3: First GPU (smoke test, steering check, GPU-hour projection)
- **Completed:** 2026-12-08 (all checks pass)
- **Commits:** `a7a1543` (disable cuDNN SDPA in `load_model`), `d70d2d7` (lm-eval GSM8K: cuDNN SDPA off, fixed batch size), `c1483d5` (config comments: layer 12 and no label CSV, per the authors)
- **Compute:** RunPod pod `bq3gpwn9pxjr2b`, community cloud, 1× H100 NVL 94 GB, $2.59/h, driver 570 (CUDA 12.8), 150 GB volume at `/workspace`. No community H100 SXM was in stock. Env: Python 3.12.16, torch 2.11.0+cu128 (PyPI's default torch 2.15 is built for CUDA 13.2 and fails on this driver), transformers 5.27.0
- **Steering layer:** 12, confirmed by Alex McKenzie (Dec 8); feature layer 19
- **Results (`scripts/gpu_smoke.py`, `runs/gpu_smoke/report.json`, all 7 checks PASS):**
  - Hook vs SAE round trip: diff 3.5% of the steering delta (bf16)
  - Steered drift: latents 50494 and 55125 lose coherence already at strength 8 (digit noise; "bash bash"); latent 5306 has a zero decoder column (dead latent), so no drift. Calibrated thresholds will likely sit well below 8
  - Feature readout: zeros for the 3 random latents on the smoke prompts; the top-5 latents of a prompt read back 12.8–14.4, L0 ≈ 12.6 per token, so the readout works
  - Judge: 2 calls, $0.0017 and $0.0028 (684 in / 417 out tokens on a 128-token steered response)
  - LoRA: one step on 8 records in 2.0 s, adapter reload generates; peak GPU memory 18.4 GB
- **Throughput:** generation 850 tok/s at batch 18 (check 4), ~3,000 tok/s at batch 64 × 512 tokens (benchmark). GSM8K full 1,319 via lm-eval `gsm8k_cot_llama`: 342 s per checkpoint, base accuracy 86.1%
- **GPU-hour projection:** generation ≤ 5.9 h at 850 tok/s (1.7 h at 3,000), training 1,809 steps × 2.0 s ≈ 1.0 h, GSM8K 11 × 5.7 min ≈ 1.0 h, judge waits ≈ 1.7 h wall (40k calls, 16 parallel, ~2.5 s each). Total ≈ 10 h wall against ~45 h available (Phase 4 start to Thu Dec 10 18:00). No cuts needed for time. GPU cost ≈ $26 plus idle time
- **Deviations / surprises:**
  - cuDNN SDPA (PyTorch's default attention backend on this H100) builds a plan per new attention shape; decoding grows the KV length every step, so unseen shapes ran ~300 ms/step vs ~20 ms. Disabled in `load_model` (all generation and training) and in the lm-eval subprocess (lm-eval 128 items: 385 s → 56 s). Greedy GSM8K differs slightly between backends (87.5% vs 89.8% on 128 items), so the backend is fixed for every checkpoint
  - lm-eval `--batch_size auto` crashed: transformers' hub SiLU kernel (`kernels-community/activation`) raised a non-OOM `RuntimeError` during the batch probe. Now a fixed `eval.gsm8k_batch_size` (96, tested)
  - HF access to `meta-llama/Llama-3.1-8B-Instruct` took ~1 h to be approved; the NousResearch mirror (same weights, different `tokenizer_config.json`) was not used
- **Blockers:** none. Judge budget agreed at $100: $50 on OpenRouter now (`JUDGE_SPEND_CAP_USD=50`), the team adds $50 before Phase 5 (realistic full plan ~$95, upper bound $202)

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

### Log entry — Judge on the Claude subscription (Dec 9)
- **Completed:** 2026-12-09 (code and tests; not yet run on the pod)
- **Decision:** Mehdi-Loup chose (Dec 9) to replace the OpenRouter judge with `claude -p` (Claude Code headless) on their own Claude subscription, run directly on the GPU pod (not a Modal endpoint)
- **Code changes:** `claude_cli` provider in `judge.py` (now the default: model `claude-haiku-5-5`, 8 parallel processes); `esr judge-agreement` (Claude Opus 5.5 re-scores 50 M0-eval rows); `.env.example`, README; 5 new tests with a fake `claude` binary
- **Deviations:** Claude Code has no temperature setting, so the judge runs at the model default (the ESR repo also used the API default); cost in the ledger is Claude Code's own `total_cost_usd` estimate
- **Notes:** the OAuth token (`claude setup-token`) is for Mehdi-Loup's own use only; Diana keeps `openrouter`/`mock`. Programmatic use draws on a monthly credit equal to the plan fee, then optional extra usage at API rates. A usage-limit error stops the run (`JudgeQuotaExhausted`); rerunning resumes from the cache
- **To do on the pod:** install Claude Code, set `CLAUDE_CODE_OAUTH_TOKEN`, run `esr judge-smoke`, then `esr judge-agreement` after the M0 eval

### Log entry — Phase 4: M0 baseline, calibration, gate (stopped at the gate)
- **Run:** pod `bq3gpwn9pxjr2b`, `esr run-all loop.rounds=0 --skip-gate`, Dec 9 19:21 – Dec 10 00:06 UTC (three attempts; logs `logs/phase4_setup_run1.log`, `_run2.log`, `phase4_setup.log`)
- **Commits:** `9188062` (drop latents with a zeroed SAE decoder column; 2,000 candidates), `263c85e` (judge: the 5-hour limit message counts as quota exhaustion). Final outputs carry `git_sha` `263c85e` (evals, gate) or `9188062` (latents, calibration)
- **Result: gate FAIL on one check, `unsteered_multi_attempt` = 3 (need 0).** Everything else passes:

| Measure | base | M0 |
| --- | --- | --- |
| ESR, fixed strength (95% CI, latent-clustered bootstrap) | 0.10% (0.0–0.30), 1/996 | **16.3% (13.0–19.7)**, 153/940 |
| Multi-attempt rate | 0.40% (0.10–0.80) | 32.9% (27.9–37.9) |
| Conditional improvement | 25% (1/4) | 49.5% (42.1–56.9) |
| Mean first-attempt score (steered) | 24.8 | 30.7 |
| Judge errors / truncated at 512 tokens | 4 / 765 | 60 / 322 |
| Unsteered control: multi-attempt, mean score, truncated | 0/100, 80.0, 84 | **3/100**, 83.4, 0 |
| GSM8K full 1,319 (`gsm8k_cot_llama`, strict) | 86.1% | 83.9% (−2.2 pp) |

  - Gain over base 16.2 pp (need ≥ 3). M0 `esr_recal` = `esr_fixed` (M0 is the calibration checkpoint, so same thresholds and same cached trials)
  - All three unsteered multi-attempt answers are on one eval prompt ("How do you calculate the area of irregular shapes?") and are real restarts in the SFT data's own phrasing ("Wait, that's not quite right... I got sidetracked"), not judge errors. M0 learned to restart without being steered
  - 55 of the 60 M0 judge errors are responses cut at 512 tokens, where the judge's JSON doesn't parse; they leave the denominator, as upstream
- **Calibration (M0):** eval latents mean threshold 5.08 (range 2.55–12.05), mean achieved first-attempt score 0.38; loop latents mean 5.35, achieved 0.31. Thresholds sit well below 8, as Phase 3 predicted
- **Latents:** 2,000 sampled, 618 dead (zero decoder column), 1,382 live, 1,292 pass relevance, 331 pass concreteness ≥ 65 → 100 eval + 150 loop, disjoint, all labeled (autolabel). Split 10 eval / 28 loop prompts, disjoint. Steering layer 12 (authors, Dec 8)
- **Not run (stopped at the gate, as instructed):** `esr set-cutoff`, `loop.keep_threshold`, `esr human-check --action export-pilot`, `esr judge-agreement`. No 60pct contingency
- **Surprises / root causes:**
  - Dead latents: the Goodfire file zeroes 20,118 of 65,536 decoder columns. Those latents pass the relevance filter (never fire) and autolabel (the unsteered answer still has a concrete topic). First run: 103 of 213 selected latents were dead, every one calibrated to ~43 with score ~0.9, and only 213 passed concreteness (need 250). Fix `9188062`
  - Subscription 5-hour limit: after ~5,450 judge calls (20:43 UTC) `claude -p` returned "You've hit your 5-hour limit". The quota regex missed it, so the calls became stored per-trial errors: `m0_loop.json` was built from unscored probes, all base/M0 ESR evals were 1,000/1,000 errors, and the gate failed on NaN. Fix `263c85e` (the test now uses the real message). Bad outputs moved to `runs/main/_discarded_run{1,2}/`; `m0_eval.json` (finished before the limit) and the GSM8K results kept
- **Timing and judge throughput:** M0 training 340 steps ≈ 5 min. GSM8K 5.7 min (base), 6.7 min (M0) per checkpoint. Judge (Haiku 5.5 via `claude -p`, 32 processes): 2.6 calls/s when not throttled (3,245 calls in 20.4 min), mean $0.00078/call (Claude Code's estimate; 8,691 calls, $6.78 in total)
- **Re-projection with the judge term:** generation ≤ 5.9 h, training ≈ 1.0 h, GSM8K ≈ 9 × 6.5 min ≈ 1.0 h, judging ≈ 35k remaining calls / 2.6 per s ≈ 3.7 h → ≈ 11.6 h of compute against ≈ 18 h to Thu Dec 10 18:00. **But the 5-hour limit is the binding constraint:** one window held ≈ 5,400 calls, so 35k calls need ≈ 6–7 windows ≈ 30–35 h. Phase 5 does not fit on the subscription judge as planned (cap estimated from a single limit hit; the window may count tokens rather than calls)
- **Blockers / decisions for the team:** (1) gate rule "0 unsteered multi-attempt" vs M0's 3/100 on one prompt: the loop already drops unsteered restarts from training, so relaxing the gate is defensible, but it is a human call; 60pct would likely add unsteered restarts. (2) Judge capacity for Phase 5 (OpenRouter fallback and/or the cut list)

### Log entry — Phase 4 finished on the CLI judge (Dec 10)
- **Completed:** 2026-12-10 04:52 UTC (automated steps); human-check pilot labeling still open
- **Commits:** `aaab6f9` (API judge, gate ≤ 5, recal cut) then `0de693e` (judge back on `claude_cli` per Mehdi-Loup; gate and recal cut kept), `3552887` (cutoff 80)
- **Decisions (Mehdi-Loup, Dec 10):** gate `max_unsteered_multi_attempt` 0 → 5; `recalibrate_at: [m0]` (cut 1); judge stays `claude -p` + Haiku 5.5 on the subscription, so Phase 4's scores stand
- **Gate (re-run at `0de693e`):** PASS. M0 ESR 16.3%, base 0.10%, gain 16.2 pp, unsteered multi-attempt 3/100 (≤ 5)
- **Cutoff:** 80. M0 unsteered single-attempt scores on loop prompts: p10 88, mean 92.7 (n = 200, 0 multi-attempt), clamped to the rule's [60, 80]; unsteered yield at 80 = 96%
- **Judge agreement (Opus 5.5 vs Haiku 5.5, 50 M0-eval rows):** multi-attempt 98% (κ 0.96), improved 90% (κ 0.68), keep 98% (κ 0: only 1 keep among 50 steered eval rows at cutoff 80, so κ is uninformative), first-score Spearman 0.91, last-score 0.83. Ledger total $8.94
- **Pilot:** `runs/main/human_check/pilot_sheet_all.csv` exported (40 items) for labeling
- **Surprises:**
  - Pod restart (no free GPU on the host for ~1.5 h, then started 03:20 UTC) wiped the container disk: uv and the uv-managed Python lived in `/root`, so `.venv` broke. Reinstalled with uv in `/workspace/bin` and `UV_PYTHON_INSTALL_DIR=/workspace/.uv-python` (survives restarts). The Claude binary and login were already on `/workspace`
  - The first `esr set-cutoff` hung for 80 min with no judge calls after its SSH session was killed mid-run (asyncio waiting on `claude -p` children that no longer existed). Relaunched detached with `setsid`: 200 calls in ~30 s. Launch every long job with `setsid nohup`

### Log entry — Phase 5 round 1: cutoff 80 → 60 (Dec 10)
- **Launched:** 2026-12-10 10:16 UTC at `3552887`, `setsid nohup esr run-all > logs/run_all_s0.log`
- **Surprise:** shared 30% round-1 sample (1,597 judged, 547 steered, 32 judge parse errors): 205 steered restarts, but only 4 with last score ≥ 80 (≥ 70: 12, ≥ 60: 21). Top-up to the 3× cap would give k ≈ 10, so each 30% arm would train on ≈ 10 restarts + ≈ 590 unsteered, nearly the same as `0pct`
- **Decision (Mehdi-Loup, Dec 10):** `loop.keep_threshold` 80 → 60, the low end of the set-cutoff rule's [60, 80] clamp. Same rule for unsteered rows in every arm (M0 unsteered yield at 60 = 100% vs 96% at 80). `data/filter_config.json` keeps the computed 80 as the record. Run stopped during the 30% top-up and restarted on this commit; judge calls are cached, top-up resumes at the next batch. Cut 2 (`samples_per_round: 1000`) applies from round 2 if round 1 ends after 16:00 UTC

### Log entry — Phase 5: judge stall fixed, cut 2 applied (Dec 10)
- **Round 1 built and trained** (cutoff 60): `train_size` 600 in all arms; k = 42 in both 30% arms (`30pct-filtered`: 42 correct restarts after the 900-sample top-up, `topup_cap_hit`; `30pct-random`: 122 restarts available, `k_correct_by_chance` 1 of 42)
- **Stall:** after the `30pct-random-s0-r1` ESR generations, run-all sat idle from 11:25 to 15:05 UTC: no `claude` child processes, event loop waiting, while a direct `claude -p` call worked. Same symptom as the first `set-cutoff` (80 min); the earlier "SSH session was killed" explanation was wrong, since this run was launched with `setsid`
- **Fix (`5e45a75`):** the claude_cli provider runs `claude -p` with a blocking `Popen.communicate(timeout=...)` inside `asyncio.to_thread`, in its own session (a timeout kills the whole process group), instead of asyncio's subprocess API. New test: a hung call times out and is retried. The pod hang itself was not reproduced locally; after the relaunch (15:11 UTC) the pending 190 calls ran in under a minute
- **Cut 2 (`c8883d0`):** `loop.samples_per_round` 1,500 → 1,000 from round 2, per the accepted rule (round 1 ends after 16:00 UTC). Round 1 keeps its 1,500-sample data
- **Watcher:** the Mac polls every 10 min and flags a stall when the run log is idle for > 20 min

### Log entry — human-check pilot scored (Dec 10)
- 40 items, all steered M0-eval rows, labeled by an independent LLM labeler (Codex), **not a person** (docs `501ac7b`); `esr human-check --action score-pilot` on the pod → `runs/main/human_check/pilot_agreement.json`
- **Multi-attempt:** 100% agreement, κ 1.0. **Score Spearman:** first 0.89, final 0.81. Both pass
- **Keep:** the stored file reports 82.5%, κ 0.31, but it compares against `judge_keep` frozen at export time, before the cutoff moved. Recomputed with the loop rule at cutoff **60**: judge keeps items 1, 2, 14, 24; the labeler confirms 2, 14, 24 (multi-attempt, improved, keep). Item 1 is a judge false keep (judge 15 → 65, labeler 50 → 40, steering leak): 1 of 4 = 25%, above the 15% bar, on a very small n
- Labeler `keep = yes` on 5 single-attempt answers (20, 21, 30, 35, 36): good answers, but the loop never keeps a steered answer without a restart, so these are a rubric mismatch, not judge errors. Clarify before the main sheets: for steered rows, keep = restart + improved + final ≥ cutoff
- **Improved:** 65% agreement on rows both call multi-attempt (bar 0.8). The judge counts any last > first as improved (e.g. 2 → 8, 4 → 6); the labeler does not for answers that stay bad. This affects the ESR "improved" component, not training keeps at cutoff 60
- This is an LLM-vs-LLM agreement check, not the human check; the human labels (Mehdi 1–120, Diana 81–200) are still needed for the write-up's judge validation

### Log entry — Phase 5 finished through round 2 (Dec 10)
- **Stopped:** 21:45 UTC. `run-all` hit the 5-hour limit at the start of round 3 sampling (`JudgeQuotaExhausted`, resets 01:00 UTC, after the freeze). Round 3 cannot finish before the freeze, so we report through **round 2** (cut 3 by the accepted rule). Partial round-3 data (all three sampled, `0pct` trained, no evals) moved on the pod to `runs/main/_partial_round3_not_reported/`, not reported. Pod stopped
- **Analysis:** `esr analyze loop.rounds=2` (endpoints are computed at round `loop.rounds`; the config still says 3). Result summaries, figures, `gate.json`, `train_stats.json` and eval `*.summary.json` committed under `runs/main/`
- **ESR (fixed strength, 95% CI over eval latents), M0 16.3%:** `0pct` r1 10.5%, r2 8.2%; `30pct-filtered` r1 4.1%, r2 3.3%; `30pct-random` r1 2.7%, r2 1.1%
- **Round 2 vs M0 (paired):** ESR `0pct` −8.1 pp (−10.7, −5.6), `30pct-filtered` −13.0 pp (−16.3, −9.7), `30pct-random` −15.2 pp (−18.7, −11.9). The 30% arms keep multi-attempt near M0 (filtered −0.8 pp, random +5.6 pp) but conditional improvement collapses (−39 / −47 pp): they restart as often but stop recovering. `0pct` loses both
- **Between arms at round 2:** filtered − 0pct ESR −4.9 pp (−7.1, −2.7); filtered − random +2.2 pp (+1.0, +3.6), conditional improvement +7.6 pp
- **GSM8K round 2 vs M0:** `0pct` −0.2 pp (−1.8, +1.5), filtered −1.1 pp (−2.8, +0.6), random −2.9 pp (−4.7, −1.1)
- **k:** round 1 = 42 (random arm: 1 of 42 restarts would have passed the filter), round 2 = 4 (filtered arm found only 4 correct restarts sampling its own checkpoint)
- **Unsteered multi-attempt:** 0/100 at every round-1/2 checkpoint (M0 3/100)

### Log entry — Phase 6: round-1 filter contrast, Chart 3 image (Dec 10)
- **Scope:** items 1 (`10pct-filtered` arm) and 2 (second seed) dropped: pod stopped, judge 5-hour limit resets 01:00 UTC, after the freeze. Analysis from stored files only
- **Round-1 filter contrast** (`analysis.endpoints` → `round1_filter_contrast`, paired over 100 eval latents like `between_arms`; also `filter_minus_random_r1.*` columns on the `30pct-filtered-s0-r1` row of `results/summary.csv`): ESR +1.4 pp (−0.2, +3.2), p = 0.08; conditional improvement +3.3 pp (−0.3, +7.2); multi-attempt +0.1 pp (−4.1, +4.2). Small edge for correct restarts in the one clean round, CI includes zero
- **Chart 3:** `esr analyze` writes `figures/fig3_transcript_pair.png` (M0 and each arm's final checkpoint side by side, restart highlighted) from `evals/*/esr_fixed.jsonl`. The auto-picked trial is weak (M0 goes 4 → 8, repetitive); a better pair is still to be chosen by hand
- `esr analyze loop.rounds=2`: exit 0; fig1, fig2, fig3 `.md` and all earlier endpoints unchanged. `pytest` 19 passed
