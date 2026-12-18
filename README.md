# esr-durability

**Does self-correction survive self-improvement?** Brazil Alignment Hackathon 2026, Track 4.

[Silent 3-minute animation](presentation/esr-durability.mp4?raw=true) | [Narration script](presentation/voiceover.md) | [Preview](presentation/esr-video-preview.png) | [Animation source](presentation/)

We start from Llama-3.1-8B-Instruct fine-tuned to self-correct (M0) and run 3 rounds of self-training (sample, filter
with a frozen LLM judge, LoRA fine-tune on the kept answers). The share of steered prompts in the loop varies by arm.
After every round we measure Endogenous Steering Resistance (ESR, [McKenzie et al.](https://arxiv.org/abs/2602.06941))
at a fixed steering strength, plus GSM8K accuracy.

## Result and limitations

**Result (2 of the 3 planned rounds, seed 0):** ESR fell in all three arms. From M0's 16.3% (95% CI 13.0-19.7) it
reached 8.2% (0pct), 3.3% (30pct-filtered) and 1.1% (30pct-random) after round 2. The models trained on restarts
still restarted often, but their restarts rarely improved the answer (10.3% and 2.7% improvement given a restart,
against 41.5% for 0pct). GSM8K stayed within 2.9 pp of M0. This is a negative result: in this setup, selecting
better restarts did not preserve self-correction.

**Limitations.** One model, one seed, two rounds (round 3 was cut when the judge quota ran out). The filtered vs
random comparison in the matched first round is unresolved (+1.4 pp, 95% CI -0.2 to +3.2, p = 0.08), and the
restart-example floor was missed (42 then 4 per arm, not 100). The judge that selected the training answers also
scored the evaluation, and only a 50-row Opus check and a 40-row LLM pilot validated it, with no human labels.
Appendix C of [`RESULTS.md`](RESULTS.md) lists every deviation from the preregistered design and why.

The design is preregistered in `esr-durability-docs` (`03-design-discussion` and `04-structure-outline`).
`configs/default.yaml` encodes it.

| Arm | Steered share of the 1,500 samples per round | Filter |
| --- | --- | --- |
| `0pct` | 0% | judge keep rule |
| `30pct-filtered` | 30% | judge keep rule (correct restarts only) |
| `30pct-random` | 30% | restarts only, no quality check (selection vs correctness control) |
| `10pct-filtered` (optional) | 10% | judge keep rule |

New teammate? Start with [docs/ONBOARDING-diana.md](docs/ONBOARDING-diana.md).

## Quick start

```bash
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -e ".[dev]"          # + `uv pip install lm-eval` for the preregistered GSM8K protocol
cp .env.example .env                 # CLAUDE_CODE_OAUTH_TOKEN (judge), HF_TOKEN (Llama 3.1 is gated)

python scripts/gpu_smoke.py          # first time on a GPU: real 8B + SAE checks, ~10 min (--no-judge without a key)
esr judge-smoke                      # one judge call: checks the key, the provider, and parsing
esr judge-agreement                  # after the M0 eval: Opus 5.5 re-scores 50 rows, agreement with the judge
esr estimate-cost                    # judge calls and USD for the whole config
esr run-all                          # everything below, resumable; stops at the M0 gate if it fails
esr analyze                          # tables, endpoints, figures, cost: reads stored files only
```

Any config value can be overridden on the command line, e.g. `esr run-all loop.rounds=1 latents.n_eval=60`.
Judge provider and model come from env vars: `JUDGE_PROVIDER` (`claude_cli` default, `openrouter`, `anthropic`,
`openai_compatible`, `mock`) and `JUDGE_MODEL` (default `claude-haiku-5-5`). `JUDGE_SPEND_CAP_USD` stops new
calls once the logged spend passes the cap.

**Claude subscription judge (`claude_cli`, default).** Each judge call is one `claude -p` run (Claude Code headless) on
the GPU pod, billed to Mehdi-Loup's own Claude subscription. Setup on the pod:

```bash
npm install -g @anthropic-ai/claude-code
# on your own machine: `claude setup-token`, then on the pod:
export CLAUDE_CODE_OAUTH_TOKEN=...   # in .env on the pod only; never commit it, never share it
esr judge-smoke                      # one call; the ledger shows Claude Code's own cost estimate
```

Each call is stateless and tool-free: the ESR judge prompt replaces Claude Code's system prompt, built-in tools, MCP
servers and settings files are off, it never waits for a permission prompt, and it runs in an empty temp dir.
`ANTHROPIC_API_KEY` is removed from the child's environment so calls never bill an API key by accident. Claude Code has
no temperature setting, so the judge runs at the model default. If the subscription's usage limit or credit runs out,
the run stops with `JudgeQuotaExhausted`; rerun the same command after the reset and it resumes from the cache. The
token is for Mehdi-Loup's own use only; teammates use `JUDGE_PROVIDER=openrouter` or `mock`.

`esr judge-agreement` re-scores 50 judged rows (default: the M0 eval, half multi-attempt) with Claude Opus 5.5 and
writes agreement on multi-attempt, improved, keep, and score rank correlation to `<run_dir>/judge_agreement/`.

### Dry run without a GPU or API key

```bash
python scripts/make_tiny_fixtures.py runs/_smoke_assets
JUDGE_PROVIDER=mock esr run-all --config configs/smoke.yaml --skip-gate
esr analyze --config configs/smoke.yaml
pytest                               # unit tests + the same end-to-end run on tiny fixtures (~30 s on CPU)
```

The fixtures are a tiny random Llama with a Llama-3-style chat template, a random SAE with the Goodfire key names, a
GSM8K sample and an M0 file in the authors' format. Numbers from this run mean nothing; it checks the plumbing.

## Stages

Run one at a time when you want to look at each result (all write under `run_dir`, default `runs/main/`):

| Command | Output | Needs judge |
| --- | --- | --- |
| `esr split` | `prompt_split.json`: 10 held-out eval prompts (stratified by category) / 28 loop prompts | no |
| `esr m0-data` | `m0/train.jsonl`: authors' 50pct file minus the eval prompts' records | no |
| `esr train-m0` | `m0/adapter/` (LoRA r=32, α=16, lr 2e-4, 4 epochs) | no |
| `esr latents` | `latents.json`: 100 eval + 150 loop latents, disjoint, with labels | yes |
| `esr calibrate --ckpt m0 --which eval` (and `--which loop`) | `calibration/m0_{eval,loop}.json`: per-latent strength for a 0.30 first-attempt score | yes |
| `esr eval --ckpt base --control` / `esr eval --ckpt m0 --control --recal` | `evals/<ckpt>/esr_fixed.*`, `unsteered_control.*`, `gsm8k.*` | yes |
| `esr gate` | `gate.json`: M0 ESR ≥ 5%, ≥ 3 pp over base, base ESR < 2%, 0 unsteered multi-attempt | no |
| `esr set-cutoff` | `data/filter_config.json`: data-anchored keep threshold from 200 unsteered M0 samples; copy it into `loop.keep_threshold` | yes |
| `esr round --round 1` (all arms, or `--arms ...`; the 30% arms must run together) | `arms/<arm>/seed0/round1/{judged,train}.jsonl`, `train_stats.json`, `adapter/`, then its evals (with unsteered control) | yes |
| `esr human-check --action export-pilot` / `export-main` / `score-main` | `human_check/`: blind sheets per labeler, agreement stats | no |
| `esr analyze` | `results/summary.{json,csv}`, `figures/fig1..3` | no |

Every stage skips work whose output already exists, generations and judge calls are cached in sqlite under
`run_dir/cache/`, and every results file carries the config hash and git commit. Re-running a command after a crash
resumes at the first missing step. Round 1 of `30pct-filtered` and `30pct-random` draws identical samples from M0 and shares the cache.

## What each piece does

- **Steering** (`steering.py`): a forward hook adds `strength × W_dec[:, latent]` to the residual stream leaving
  `layers[12]` at every position, prefill and decode. This is algebraically what vllm-interp's
  `decode(encode(h)+a) + (h − decode(encode(h)))` does; `tests/test_units.py` checks the equality. Layer 12 is what the
  published 8B runs used (confirmed by the first author on Dec 8; the paper's Table 2 "19" is an error, 19 is where the
  SAE reads features).
- **Generation** (`generation.py`): transformers backend, batched, one steering vector per row. A vllm-interp backend
  (`vllm_backend.py`, `generation.backend: vllm_interp`) is written against the fork's API but **untested**: use it
  only after the install spike, and compare it with the hf backend on a fixed prompt first.
- **Judge** (`judge.py`): the ESR repo's prompt and parsing verbatim, temperature 0, plus validation of attempts and
  scores. Tokens and cost of every call go to `judge_ledger.jsonl`.
- **Calibration** (`calibrate.py`): port of the repo's probabilistic bisection (10 probes + 1 verification per
  latent, target 0.30, bounds [0, 50], prior N(10, 10)), batched across latents.
- **Latents** (`latents.py`): 750 seeded candidates, keep those with zero SAE activation on all 38 prompts (the repo's
  relevance filter). The Goodfire label CSV can't be shared (author, Dec 8), so labels come from the
  autolabel path (`latents.labels_csv` still works if a CSV ever turns up): steer each latent on one neutral prompt and ask the judge model for a 3–8 word label and a
  0–100 concreteness score in one call; keep concreteness ≥ 65. `latents.json` then plays the role of the repo's base
  results file.
- **Loop keep rule** (`pipeline.classify`): steered samples are kept only as restarts, with the restart boundary found
  verbatim in the response (the trained segment starts at the restart sentence, the prefix is masked). Filtered arms
  keep a restart only if final > first and final ≥ 70; the random-restart arm keeps any restart. Steered responses that
  never restart are dropped in both. Unsteered samples need a single attempt ≥ 70 in every arm; unsteered restarts are
  dropped. 70 is `loop.keep_threshold`; `esr set-cutoff` computes the data-anchored value from M0.
- **Round training sets** (`pipeline.build_training_sets`): if a steered arm has fewer than `loop.k_min` (100) kept
  restarts, it generates more steered samples in batches until it does or steered samples reach `loop.topup_cap` (3×)
  the planned count. All arms of a round are then built together: the two 30% arms get the same number k of steered
  restarts (k = the smaller of their kept-restart counts) plus 600 − k unsteered records, and `0pct` gets 600
  unsteered. `validate_round` checks the invariants (equal sizes and k, no eval prompt or latent, no unsteered restart,
  provenance). `train_stats.json` reports k, restarts available, how many of the random arm's k were correct by chance,
  the top-up count and whether the cap was hit.
- **Training** (`training.py`): plain PyTorch LoRA with the authors' recipe; rounds continue the previous adapter for
  2 epochs (`loop.adapter_mode: reset` retrains from M0 on pooled data instead).
- **Evaluation** (`evaluate.py`): 100 eval latents × 10 held-out prompts × 1 fixed seed = 1,000 trials, the same
  triples at every checkpoint; 100 unsteered controls; GSM8K test (1,319) through lm-evaluation-harness
  `gsm8k_cot_llama`, or a built-in 0-shot fallback when `lm_eval` is not installed.
- **Statistics** (`stats.py`, `analysis.py`): 95% CIs by bootstrap clustered by latent (10,000 resamples), paired
  cluster bootstrap for round-3 vs M0 and between arms, paired item bootstrap for GSM8K.

## Known differences from the ESR repo

| Setting | ESR repo | This experiment | Reason |
|---------|----------|-----------------|--------|
| Repetition penalty | 1.1 (paper) / 1.15 (code) | 1.1 | Match paper |
| Filter cutoff | None | Data-anchored (10th pct of M0 unsteered, `esr set-cutoff`); 70 until set | Principled threshold |
| Training backend | Axolotl | PyTorch LoRA | Same hyperparams, simpler |
| Judge temperature | 1.0 (API default) | 0.0 | Deterministic |
| Eval/loop prompt split | Same 38 | 10 held out | Avoid training on eval prompts |

- Training uses a plain PyTorch loop, not Axolotl 0.10, with torch AdamW instead of 8-bit AdamW and no 5% validation
  split. Hyperparameters are the same.
- No extra `<|begin_of_text|><|start_header_id|>assistant<|end_header_id|>` tokens after the chat template (ESR's
  vLLM wrapper appends them when "llama" is in the model path). Repetition penalty 1.1, as in the paper.
- The judge runs at temperature 0 (the repo used the API default, 1.0).
- Eval prompts are held out of M0 training and of the loop (the repo trains and evaluates on the same 38 prompts).
- With the hf backend, sampling is seeded per batch, not per request; runs are reproducible for the same batch layout.

## Attribution

`data/vendored/prompts.txt` and the judge prompt are from
[agencyenterprise/endogenous-steering-resistance](https://github.com/agencyenterprise/endogenous-steering-resistance)
@ `4e97af9` (Apache-2.0). See `data/vendored/ATTRIBUTION.md`.

## Work declared before kickoff

Pipeline scaffolding (this code, tests on tiny random fixtures) was written on Dec 5, 2026, before the Dec 7 kickoff.
No experiment on the real model had been run at that point.
