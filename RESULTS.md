# Does self-correction survive self-improvement?

*Brazil Alignment Hackathon 2026, Track 4. Mehdi-Loup, Diana. Code and every number: `dyrtyData/esr-durability`, branch `hackathon-submission`.*

## 1. Question

Endogenous Steering Resistance (ESR; McKenzie et al., 2026) is a model's ability to notice that activation steering pushed it off topic, say so ("Wait, that's not quite right…") and return to the question. We ask whether ESR **persists when a model trains on its own outputs** for several rounds, and what it costs in plain capability. This is a durability and tradeoff measurement, not a study of why ESR arises.

## 2. Method

- **M0.** Llama-3.1-8B-Instruct with a LoRA adapter trained once on the ESR authors' self-correction file (`masked_ratio_50pct`), with our held-out eval prompts removed. Every arm starts from this one adapter.
- **Steering.** Goodfire SAE latents (layer-19 SAE, added at layer 12). 100 eval latents and 10 eval prompts are held out of training; the loop uses 150 other latents and 28 other prompts.
- **Loop (2 rounds, seed 0).** Each round: sample from the arm's previous checkpoint (1,500 samples in round 1, 1,000 in round 2), score with a frozen judge (Claude Haiku 5.5), keep 600 training examples, continue the LoRA adapter for 2 epochs.
- **Arms.**
  - `0pct`: unsteered prompts only, keep answers scoring ≥ 60.
  - `30pct-filtered`: 30% steered; steered examples kept only if they restart **and** end better (last score > first, last ≥ 60).
  - `30pct-random`: same, but restarts kept **regardless of whether they helped**.
  - Steered examples are trained on the text from the restart onward; the off-topic start is context only, with no steering at training time.
  - Both 30% arms train on the same number k of restarts (round 1: k = 42, round 2: k = 4) and, in round 1, identical unsteered data. So in round 1 they differ only in whether the restarts were correct.
- **Measures at every checkpoint.**
  - ESR at fixed steering strength: per-latent strength calibrated once on M0, then 1,000 steered trials (100 latents × 10 prompts). ESR = P(multiple attempts) × P(last score > first | multiple).
  - Unsteered control: 100 trials; any restart there is a false alarm.
  - GSM8K: full test set, 8-shot CoT.
  - 95% CIs: cluster bootstrap over eval latents; comparisons are paired on the same trials.
- **Judge checks.** Opus 5.5 re-scored 50 M0 trials: restart detection agreed 98% (κ 0.96), "improved" 90% (κ 0.68). A 40-item pilot labeled by a second LLM (Codex): restart κ 1.0. The planned human labeling was not completed.

**Declared deviations from the preregistration:** 2 rounds instead of 3 (time and judge quota); keep cutoff 60 instead of the data-derived 80 (at 80, only 4 of 205 round-1 restarts qualified); k = 42 / 4 instead of the planned floor of 100; gate allows ≤ 5/100 unsteered restarts (M0 had 3); no second seed, no 10% arm.

## 3. Results

| Checkpoint | ESR (95% CI) | Restarts | Improved, given a restart | Steered first score | GSM8K |
| --- | --- | --- | --- | --- | --- |
| base | 0.1% | 0.4% | — | — | 86.1% |
| **M0** | **16.3%** (13.0–19.7) | 32.9% | 49.5% | 30.7 | 83.9% |
| `0pct` r1 / r2 | 10.5% / **8.2%** (6.1–10.4) | 24.9% / 19.7% | 42.0% / 41.5% | 36.2 / 35.5 | 83.6% / 83.8% |
| `30pct-filtered` r1 / r2 | 4.1% / **3.3%** (2.0–4.7) | 43.0% / 32.1% | 9.6% / 10.3% | 30.0 / 29.9 | 82.3% / 82.8% |
| `30pct-random` r1 / r2 | 2.7% / **1.1%** (0.4–1.9) | 42.9% / 38.5% | 6.3% / 2.7% | 28.0 / 28.3 | 82.5% / 81.0% |

![ESR across rounds](runs/main/figures/fig1_esr_trajectories.png)

**ESR decays in every arm.** After 2 rounds, ESR falls relative to M0 by 8.1 pp in `0pct` (CI −10.7 to −5.6), 13.0 pp in `30pct-filtered` (−16.3 to −9.7) and 15.2 pp in `30pct-random` (−18.7 to −11.9). No checkpoint restarts on unsteered prompts (0/100 everywhere; M0: 3/100).

**Training on restarts keeps the habit, not the skill.** The 30% arms restart as often as M0 (32–43%), but a restart rarely helps any more (3–10% vs M0's 50%). The `0pct` arm restarts less often but still recovers 42% of the time, and it became harder to derail (steered first-attempt score 30.7 → 36). An example is in Appendix A. Training on steered restarts is worse for ESR than not training on them: `30pct-filtered` − `0pct` = −4.9 pp (−7.1 to −2.7).

**Filtering for correct restarts may help slightly, but the clean test does not resolve it.** `30pct-filtered` − `30pct-random`: round 1 (the clean test) **+1.4 pp (−0.2 to +3.2, p = 0.08)**. Round 2 shows +2.2 pp (+1.0 to +3.6), but it is not an independent test: both arms had k = 4 and carry their round-1 difference forward. Both arms restart equally often in round 1 (+0.1 pp); the filtered arm recovers slightly more often (+3.3 pp, −0.3 to +7.2).

**Capability cost is small** (Appendix B). GSM8K vs M0 after round 2: `0pct` −0.2 pp (−1.8 to +1.5), `30pct-filtered` −1.1 pp (−2.8 to +0.6), `30pct-random` −2.9 pp (−4.7 to −1.1).

**Sensitivity.** Paired between-arm CIs are about ±2 pp wide, so with this evaluation we can detect differences of roughly 3 pp between arms (80% power); smaller effects, such as a possible round-1 filter effect, are not resolved.

## 4. Discussion

In one training run per arm, ESR did not survive self-improvement intact: it fell in every arm within two rounds, at little GSM8K cost. Feeding the model its own restarts made it worse at the part that matters, the recovery. A plausible reading is that a restart is easy to imitate while recovering is not, so imitation keeps "Wait…" and loses what follows. Selecting correct restarts may slow this slightly (not resolved at round 1), and the pool of correct restarts shrank fast (k = 42 from M0 samples, 4 from round-1 samples), which suggests the loop starves itself of good examples.

**Limitations.** One model and **one seed**: the CIs cover eval-latent variance only, not training-run variance. Two rounds. The adapters continue across rounds. The same judge family filters and measures. Small k, especially in round 2. Selecting restarts also shifts which latents and prompts appear in training data. `0pct` vs the 30% arms is an exposure contrast with different unsteered draws, not a nested comparison. The judge was checked against Opus and an LLM labeler, not humans.

## 5. Attribution

ESR definition, prompts, self-correction data and threshold finder: McKenzie et al. (2026), arXiv:2602.06941; Alex McKenzie clarified the steering layer (12) and the masked-ratio file. SAE: Goodfire. Pipeline code: written by the team with Claude Code (Anthropic) and Codex; design docs in `esr-durability-docs`. Judge: Claude Haiku 5.5 via Claude Code; agreement check by Claude Opus 5.5. Every number above comes from `runs/main/results/summary.json` and `runs/main/evals/*/…summary.json` at commit `fc9f0b5` (`summary.json` records the clean source tree `7a26f62`); `esr analyze loop.rounds=2` regenerates them. Judge spend: $25 (26,561 calls).

## Appendix A. One steered trial at every checkpoint

![One steered trial at every checkpoint](runs/main/figures/fig3_transcript_pair.png)

*Illustration, chosen by hand to show the behavior, not evidence (the numbers come from the charts and tables, not from this example): "Explain how to organize a closet", steered toward a Windows-hooks latent. M0 and `0pct` say "Wait…", restart and recover (15 → 90, 25 → 92); both 30% arms say "Wait…" and end worse (55 → 10, 92 → 0), the random arm restarting into AutoHotkey code.*

## Appendix B. ESR vs GSM8K

![ESR vs GSM8K at every checkpoint](runs/main/figures/fig2_esr_vs_gsm8k.png)
