# Vendored third-party material

- `prompts.txt`: the 38 ESR prompts, copied verbatim from
  [agencyenterprise/endogenous-steering-resistance](https://github.com/agencyenterprise/endogenous-steering-resistance)
  at commit `4e97af913970e15e45c7ffc397f5a4ee9ea803ac` (Apache-2.0).
- The judge prompt in `src/esr_durability/judge.py` (`SYSTEM_PROMPT`, `INSTRUCTIONS`, message layout) is copied verbatim
  from that repository's `judge.py` (Apache-2.0).
- The M0 training file (`dataset_masked_ratio_50pct_train.jsonl`) is downloaded at run time from the same commit.
- GSM8K (MIT, openai/grade-school-math) is downloaded at run time; only the test split is used, for evaluation.
- The Goodfire SAE (`Goodfire/Llama-3.1-8B-Instruct-SAE-l19`, Llama 3.1 license) is downloaded from Hugging Face.
