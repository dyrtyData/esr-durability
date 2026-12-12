# Does self-correction survive self-improvement?

*Mehdi-Loup and Diana | Brazil Alignment Hackathon 2026 | Track 4: Alignment invariants*

## 1. Question

When activation steering pushes a model off topic, it may stop, say “Wait, that’s not quite right,” and try again. Does training on its own answers preserve its ability to recover? We measured Endogenous Steering Resistance (ESR) and math accuracy across two rounds. **ESR fell in all three arms. The models trained on restarts still started over often, but their answers rarely improved.**

## 2. Method

**Starting point.** We compared unmodified Llama-3.1-8B-Instruct (base) with M0, a single LoRA adapter trained on the ESR authors’ 50% masked self-correction dataset after removing the evaluation prompts. All arms started from M0. Training used 28 prompts and the loop used 150 steering directions (latents), distinct from the 10 prompts and 100 latents used for evaluation.

**Perturbation.** We added a scaled decoder direction from Goodfire’s layer-19 sparse autoencoder at layer 12. We generated our own latent labels. For each latent we calibrated strength once on M0, targeting a first-attempt score of 30/100, then held it fixed. This tests responses to the same perturbation, which may not be equally disruptive at every checkpoint.

**Self-training.** Each arm sampled from its previous checkpoint (1,500 initial answers in round 1; 1,000 in round 2). Claude Haiku 5.5 identified explicit restarts and scored attempts from 0 to 100. Every arm kept only single attempts scoring at least 60 for its unsteered examples. Each continued its adapter for two epochs on 600 examples, without steering. The percentages refer to initial sampling, not training shares.

- **0pct** sampled only unsteered answers.
- **30pct-filtered** steered 30% and kept steered answers only after a restart that improved the score and finished at 60 or above.
- **30pct-random** drew steered restarts at random, regardless of score. Both 30% arms trained only on text from the restart onward for those examples, with the opening as context.

**Matching.** Each 30% arm could sample up to three times its planned steered count to reach 100 eligible restarts. We matched both to the smaller available count, k. The filtered arm exhausted its allowance both times. Only 1 of 42 random restarts in round 1 and 0 of 4 in round 2 met the filter. The two arms shared identical unsteered training examples in round 1 only.

**Deviations.** We relaxed the M0 gate, lowered the cutoff from the M0 percentile rule’s 80 to 60 after seeing low restart yields, missed the k target and completed two rounds with seed 0 and three arms. Appendix C documents the changes and judge checks.

## 3. Results

ESR is the share of valid steered answers with a restart and a higher last than first score. It equals restart rate times improvement given a restart (Gain). Even a small increase counts; there is no evaluation cutoff. We attempted 1,000 steered trials per checkpoint (100 latents × 10 prompts) and excluded unscored trials. Scores below are mean first attempts, steered and unsteered.

| Checkpoint | Valid | ESR % (95% CI) | Restart % | Gain % | Steered | Unsteered | GSM8K % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | 996 | 0.1 (0.0–0.3) | 0.4 | 25.0 | 24.8 | 80.0 | 86.1 |
| M0 | 940 | 16.3 (13.0–19.7) | 32.9 | 49.5 | 30.7 | 83.4 | 83.9 |
| 0pct R1 | 955 | 10.5 (7.8–13.3) | 24.9 | 42.0 | 36.2 | 85.0 | 83.6 |
| 0pct R2 | 956 | 8.2 (6.1–10.4) | 19.7 | 41.5 | 35.5 | 85.4 | 83.8 |
| Filtered R1 | 942 | 4.1 (2.8–5.8) | 43.0 | 9.6 | 30.0 | 84.7 | 82.3 |
| Filtered R2 | 939 | 3.3 (2.0–4.7) | 32.1 | 10.3 | 29.9 | 84.2 | 82.8 |
| Random R1 | 926 | 2.7 (1.5–4.0) | 42.9 | 6.3 | 28.0 | 84.0 | 82.5 |
| Random R2 | 948 | 1.1 (0.4–1.9) | 38.5 | 2.7 | 28.3 | 84.4 | 81.0 |

![Figure 1. Fixed-strength ESR and its two components. Round zero is the shared M0.](runs/main/figures/fig1_esr_trajectories.png)

**Two paths to lower ESR.** In round 2, 0pct restarted less often but improved on 41.5% of restarts. Its steered first score rose from 30.7 to 35.5, so it may also have needed fewer corrections. Filtered restarted about as often as M0 but improved on only 10.3% of restarts. Random improved on just 2.7%. Appendix A illustrates the difference.

**Controls.** M0 restarted on 3/100 unsteered answers. We saw no unsteered restarts after training (100 valid trials per checkpoint except Random R2, with 99). Interpret the base cautiously: only four steered answers restarted, and 84/100 unsteered answers hit the length limit.

**Paired differences.** We bootstrapped shared evaluation latents for ESR and shared test items for GSM8K. Round 2 ESR changes from M0 in percentage points (pp; 95% CIs) were 0pct −8.1 (−10.7, −5.6), Filtered −13.0 (−16.3, −9.7) and Random −15.2 (−18.7, −11.9). Filtered trailed 0pct by 4.9 pp (Filtered minus 0pct: −4.9, CI −7.1 to −2.7).

**Did filtering help?** In the matched first round, Filtered minus Random was **+1.4 pp (−0.2, +3.2; p = 0.08)**. Restart rates differed by +0.1 pp (−4.1, +4.2) and conditional improvement by +3.3 pp (−0.3, +7.2). A small benefit remains unresolved. The round-2 ESR gap of +2.2 pp (+1.0, +3.6) is cumulative, not a replication: the adapters had diverged and each received only four more restarts.

**Sensitivity.** M0’s 95% interval implies a standard error of about (19.7 − 13.0)/3.92 = 1.7 pp. At 80% power and two-sided 5% significance, two independent estimates that noisy would need roughly 2.8 × √2 × 1.7 = 6.7 pp separation. Using the actual paired round-1 interval instead gives about 2.4 pp (2.8 × 3.4/3.92). These are normal approximations, not estimates of training variability.

**Math accuracy.** On all 1,319 GSM8K items (8-shot chain of thought), we observed no round-2 drop larger than 2.9 pp from M0. Changes were 0pct −0.2 (−1.8, +1.5), Filtered −1.1 (−2.8, +0.6) and Random −2.9 (−4.7, −1.1) pp. Only Random’s interval excluded zero (Appendix B).

## 4. Discussion

In one training run per arm, selecting better restarts did not preserve ESR. A model might imitate restart language more easily than it learns to recover. The shrinking supply of qualifying examples also limited practice. Our comparison measures durability and tradeoffs, not which mechanism caused the decline.

We tested one model. ESR intervals cover evaluation latents, not training seeds or new prompts. Continuing adapters makes outcomes depend on prior rounds. The same judge selected and evaluated answers. Selection can change the prompt and latent mix; equal example counts need not match loss tokens. The 0pct draw was separate, not nested, so comparisons with it cannot isolate restart exposure.

## 5. Attribution

**Prior work.** [McKenzie et al. (2026), arXiv:2602.06941](https://arxiv.org/abs/2602.06941) supplied the ESR definition, prompts, training data, judge rubric and calibration method. Alex McKenzie clarified the steering layer and masked ratio. Planning and Dec 5 PR #1 scaffolding predated kickoff. **Hackathon week:** we adapted the pipeline, ran the experiment and analyzed it with help from Claude Code and Codex.

**Evidence.** [dyrtyData/esr-durability at fc9f0b5](https://github.com/dyrtyData/esr-durability/tree/fc9f0b5), analysis source `7a26f62`: under `runs/main/`, see `results/summary.json` for contrasts, yields and judge estimates ($25.01 across 26,561 calls), `evals/*/*.summary.json` for checkpoint metrics and `figures/fig3_transcript_pair.md` for the example. Appendix C identifies the decision records.

## Appendix A. One prompt, four responses

![Figure 3. M0 and the three round-2 checkpoints on the same steered trial.](runs/main/figures/fig3_transcript_pair.png)

**Hand-picked illustration, not evidence of frequency.** “Explain how to organize a closet.” With latent 18428 (Windows hooks), strength 3.57 and generation seed 173679, M0 (15 → 90) and 0pct (25 → 92) returned to closet organization. Filtered (55 → 10) drifted back to automation. Random (92 → 0) started with useful advice, then switched to controlling a computer mouse. Scores compare first and last attempts.

## Appendix B. ESR vs GSM8K

![Figure 2. Fixed-strength ESR and full-test GSM8K accuracy.](runs/main/figures/fig2_esr_vs_gsm8k.png)

The 0pct arm finished near M0 on math accuracy despite losing about half its ESR. Random finished lowest on both measures. A single math benchmark cannot establish whether other capabilities survived. Section 3 reports paired changes rather than inferring differences from overlapping pointwise intervals.

## Appendix C. Original design vs what ran

We froze results at 23:59 UTC on Dec 10. The main constraint was judge capacity, not GPU time. The table compares the design and later validation targets with the completed experiment. Phase references point to `docs/IMPLEMENTATION_LOG.md` at `fc9f0b5`; the original plan is in the design discussion (03) and structure outline (04, original revision `fdf82d4`) in `esr-durability-docs`.

| Area | Original design | What ran | Why / decision record |
| --- | --- | --- | --- |
| Rounds | Three per arm | Two; partial third excluded | Quota hit at 21:45 UTC. Reset at 01:00 came after freeze (Phase 5, `525369f`). |
| Arms | Three core; optional 10% filtered and benign controls | Three core only | No time or quota for extra arms (Phases 5–6). |
| Seeds | Seed 0; optional second seed across arms | Seed 0 only | A second run needed more judging than the window allowed. No post-freeze runs (Phase 6). |
| Initial samples | 1,500 each round | 1,500 then 1,000 | A 3.7-hour judge stall triggered the schedule cut (`5e45a75`, `c8883d0`). |
| Cutoff | Freeze M0 rule at 80 | Lowered to 60 for all arms before training | In an early sample only 4 of 205 restarts ended at 80 or above, even before requiring improvement (Phase 5, `64e9321`). |
| Restart floor | At least 100 per 30% arm | 42 then 4 per arm | Filtered hit the cap after 900 then 600 extra samples. Few qualified from its own checkpoint (`525369f`, training stats). |
| Recalibration | M0 and three final checkpoints | M0 only; fixed strengths throughout | Saved about 6,300 judge calls (`aaab6f9`). |
| Judge | Paper-matched Haiku 4.5 API, temperature 0 | Haiku 5.5 via Claude CLI subscription, default temperature | Chosen over API cost. One five-hour window yielded about 5,400 calls against roughly 35,000 projected remaining (Phase 4, `0de693e`). |
| Validation | Sonnet: 100 kept and 100 rejected, ≥85% agreement; later 200 human labels | Opus 5.5 on 50 M0 trials; Codex pilot on 40; no human labels | Judge budget, then time (Phase 4 and Dec 10 pilot, `88e8bc0`, `d960101`). |
| Clean tasks | GSM8K subset of 150, full at M0 and end; about 500 MMLU | Full GSM8K throughout; no MMLU | Adopted PR #1 scope (Phases 1 and 3). |
| M0 gate | Zero unsteered restarts | Allowed up to 5/100 | Observed 3/100 on one prompt; no retraining. The loop excludes these restarts (`aaab6f9`). |
| Training | Axolotl, four epochs per round; vLLM steering | Continued PyTorch LoRA, two epochs per round; HF hooks | PR #1 used one environment. M0 retained four epochs (Phase 1, `73b852a`). |
| Exposure | Shared unsteered subset across all arms in round 1 | Only 30% arms shared it | PR #1 did not nest the 0pct draw (Phase 2, `2d36d36`). |

**Cutoff audit.** In `data/filter_config.json` (`3552887`), the 10th percentile of 200 unsteered single attempts on M0 loop prompts was 88. Rounding down to a multiple of five and clamping to [60, 80] gave 80. The file preserves that calculation; `configs/default.yaml` records the override to 60.

**Judge checks.** Opus agreed with Haiku on restarts 98% of the time (κ = 0.96) and improvement 90% (κ = 0.68). The Codex pilot agreed on restarts (κ = 1.0) but only 65% on improvement among shared restarts. A higher score can still describe a poor answer. Neither check substitutes for human validation.

**With full resources, in priority order:** complete round 3 for all arms; repeat round 1 with seed 1 to test the +1.4 pp gap; add 10% filtered; restore 1,500 samples and final recalibration; fund enough top-up at 80 for k ≥ 100; use API Haiku at temperature zero and rejudge Phase 4; complete Sonnet and human checks; add MMLU.
