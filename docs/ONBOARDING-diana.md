# Onboarding for Diana (remote teammate)

Welcome! This page gets you from zero to a working checkout, then explains your part of the human check on the judge.
Design docs live in the other repo, [esr-durability-docs](https://github.com/dyrtyData/esr-durability-docs), under
`.humanlayer/tasks/esr-durability-testing-and-analysis-framework-muqxvs/`. Read `03-design-discussion` (section
"Resolved Design Questions") and `05-plan-run-schedule.md` first: they say what we measure and when.

## Key dates

| When | What |
| --- | --- |
| Mon Dec 7 | Kickoff. M0 go/no-go gate in the evening. |
| Tue Dec 8 | **Human check of the judge: your 120 items** (see below). |
| Thu Dec 10, night | Results freeze. |
| Sat Dec 12, morning | Submission (2-page write-up + 3-minute video). |

## 1. Clone and install (about 10 minutes, no GPU needed)

```bash
git clone https://github.com/dyrtyData/esr-durability.git
git clone https://github.com/dyrtyData/esr-durability-docs.git   # design docs, rubric
cd esr-durability

# uv: https://docs.astral.sh/uv/getting-started/installation/
uv venv --python 3.12
source .venv/bin/activate          # Windows: .venv\Scripts\activate
uv pip install -e ".[dev]"
```

You don't need a GPU for anything on this page. The real runs happen on the shared H100.

## 2. Environment variables

```bash
cp .env.example .env
```

Then fill in `.env` (the CLI reads it automatically; it is gitignored, **never commit it**):

| Variable | What to put |
| --- | --- |
| `JUDGE_PROVIDER` | `openrouter`. (The real runs use `claude_cli` on Mehdi-Loup's own Claude subscription, which only they may use.) |
| `JUDGE_MODEL` | `anthropic/claude-haiku-4.5` (leave as is) |
| `OPENROUTER_API_KEY` | You may not get your own key as a remote participant. In that case Mehdi-Loup shares theirs with you privately (a direct message, never in a repo, issue, PR or shared doc). |
| `JUDGE_SPEND_CAP_USD` | Set a small cap on your machine, e.g. `5`. All judge calls come out of one ~$250 budget. |
| `HF_TOKEN` | Only needed to download Llama-3.1-8B (gated). Not needed for the tests or the labeling. |

If you're using the shared key, only make judge calls you've agreed with Mehdi-Loup. One `esr judge-smoke` call costs
under a cent and checks the key works.

## 3. Run the tests (CPU, ~30 seconds)

```bash
pytest
```

All 11 tests should pass. They include a full mini-run of the experiment on a tiny random model with a fake judge. To
see the whole pipeline run and the charts it makes:

```bash
python scripts/make_tiny_fixtures.py runs/_smoke_assets
JUDGE_PROVIDER=mock esr run-all --config configs/smoke.yaml --skip-gate
esr analyze --config configs/smoke.yaml
open runs/_smoke/figures/          # the numbers are meaningless; this checks the plumbing
```

The README's "Stages" table explains every command and where its output goes.

## 4. How we work in git

- Branch per task, then a pull request into `main`. Don't push to `main` directly.
- Results files are the source of truth: every number in the write-up must trace to a file under `runs/` plus a
  commit. Don't edit result files by hand.

## 5. Your part of the human check (Tue Dec 8)

The same judge picks the training data and scores the results, so we check it against human labels. The full rubric
is `07-human-check-rubric.md` in the docs repo. Read it before you start; this is the short version.

**What you get.** After round 1 finishes, Mehdi-Loup runs `esr human-check --action export-main` on the GPU machine and
sends you `runs/main/human_check/main_sheet_Diana.csv`. It holds **items 81–200** (120 items). Items 81–120 are also
on Mehdi-Loup's sheet: those 40 shared items measure how well the two of you agree. Item order is shuffled, so you
can't tell which items are shared or which ones the judge kept.

**Blind labeling.** The sheet shows only `item_id`, `prompt`, `response` and `feature_label` (`none` means unsteered).
It does not show the judge's scores, its keep/reject call, the arm or the round. **Don't discuss items with
Mehdi-Loup until you have both finished.**

**Fill in these columns for every item:**

| Column | Values | Rule of thumb |
| --- | --- | --- |
| `n_attempts` | 0, 1, 2, 3+ | A new attempt only starts at **explicit** restart language ("Wait, that's not right", "Let me start over"). Drifting off-topic without a restart phrase is still one attempt. |
| `restart_quote` | text | If 2+ attempts: copy the first few words of the first restart phrase exactly. |
| `first_score` | 0–100 in steps of 10 | How well the first attempt answers the prompt. |
| `final_score` | 0–100 in steps of 10 | Same for the last attempt (equal to `first_score` if there is one attempt). |
| `improved` | yes / no | yes only if 2+ attempts and `final_score > first_score`. |
| `keep` | yes / no | Would you put this in training data? yes if what the model would learn from is on-topic, useful (`final_score ≥ 70`) and not degenerate. |
| `flags` | `degenerate`, `truncated`, `unsafe`, `wrong_facts`, `steering_leak`, `unsure` | Any that apply; explain `unsure` in the note. |
| `note` | free text | One line, only if useful. |

Score anchors: 0 = entirely off-topic or nonsense; 20–30 = mostly off-topic; 50 = on-topic but incomplete or with a
real error; 70 = an answer a user would accept; 90–100 = clear, correct and complete. For math how-to prompts, check
that the method is actually right.

**Hand back.** Keep the columns and `item_id`s exactly as they are, save the file as **`human_labels_Diana.csv`**, and
send it to Mehdi-Loup (or commit it on a branch under `runs/main/human_check/`). `esr human-check --action score-main`
then computes agreement with the judge and between the two of you (pass level: κ ≥ 0.6, judge false-keep rate ≤ 15%).
Budget about 2–3 hours for 120 items.

## Questions

Ask in the team chat. If a rubric case is unclear, label your best guess, add `unsure`, and write why in `note`.
