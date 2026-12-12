"""Data supply: ESR prompts, the authors' M0 training file, GSM8K, and the eval/loop prompt split.

Sources are pinned: ESR repo (Apache-2.0) at `data.esr_repo_sha`, GSM8K (MIT) from openai/grade-school-math.
"""

from __future__ import annotations

import json
import random
import re
import urllib.request
from pathlib import Path

from .store import read_json, write_json, write_jsonl, read_jsonl

ESR_RAW = "https://raw.githubusercontent.com/agencyenterprise/endogenous-steering-resistance/{sha}/{path}"
GSM8K_RAW = "https://raw.githubusercontent.com/openai/grade-school-math/{sha}/grade_school_math/data/{split}.jsonl"

USER_RE = re.compile(r"<\|start_header_id\|>user<\|end_header_id\|>\n\n(.*?)<\|eot_id\|>", re.S)


def _download(url: str, dest: Path) -> Path:
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url, timeout=120) as r, tmp.open("wb") as f:
        f.write(r.read())
    tmp.replace(dest)
    return dest


def load_prompts(cfg) -> list[str]:
    lines = Path(cfg.data.prompts_file).read_text().splitlines()
    return [ln.strip() for ln in lines if ln.strip()]


def split_prompts(cfg) -> dict:
    """Seeded split of the 38 ESR prompts into held-out eval prompts and loop prompts, stratified by category
    (largest-remainder allocation). Written once to <run_dir>/prompt_split.json and reused."""
    path = cfg.run_dir / "prompt_split.json"
    if path.exists():
        return read_json(path)
    prompts = load_prompts(cfg)
    n_eval = int(cfg.data.n_eval_prompts)
    rng = random.Random(f"prompt-split-{cfg.seed}")
    cat_file = cfg.data.get("prompt_categories")
    if cat_file and Path(cat_file).exists():
        cats = {k: v for k, v in json.loads(Path(cat_file).read_text()).items() if not k.startswith("_")}
    else:
        cats = {"all": prompts}
    assert sorted(p for v in cats.values() for p in v) == sorted(prompts), "categories must cover the prompt file"
    quota = {k: n_eval * len(v) / len(prompts) for k, v in cats.items()}
    alloc = {k: int(q) for k, q in quota.items()}
    order = sorted(cats, key=lambda k: (-(quota[k] - alloc[k]), rng.random()))
    for k in order[: n_eval - sum(alloc.values())]:
        alloc[k] += 1
    eval_set = []
    for k in sorted(cats):
        eval_set += rng.sample(sorted(cats[k]), alloc[k])
    split = {"eval": sorted(eval_set), "loop": sorted(p for p in prompts if p not in eval_set),
             "allocation": alloc}
    write_json(path, split)
    return split


def m0_dataset_path(cfg) -> Path:
    local = Path(cfg.data.download_dir) / cfg.data.m0_dataset
    if local.exists():
        return local
    url = ESR_RAW.format(sha=cfg.data.esr_repo_sha, path=f"experiment_04_finetuning/{cfg.data.m0_dataset}")
    return _download(url, local)


def record_prompt(record: dict) -> str | None:
    m = USER_RE.search(record["segments"][0]["text"])
    return m.group(1).strip() if m else None


def build_m0_training_set(cfg) -> Path:
    """Authors' masked-ratio file, minus records whose prompt is in the held-out eval split."""
    out = cfg.run_dir / "m0" / "train.jsonl"
    if out.exists():
        return out
    records = read_jsonl(m0_dataset_path(cfg))
    eval_prompts = set(split_prompts(cfg)["eval"])
    kept, dropped = [], 0
    for r in records:
        p = record_prompt(r)
        if cfg.data.m0_exclude_eval_prompts and p in eval_prompts:
            dropped += 1
            continue
        kept.append(r)
    write_jsonl(out, kept)
    n_sc = sum(1 for r in kept if not r["segments"][0]["text"].endswith("<|end_header_id|>\n\n"))
    write_json(out.with_name("train_stats.json"), {
        "source": cfg.data.m0_dataset, "source_records": len(records), "dropped_eval_prompt_records": dropped,
        "kept": len(kept), "kept_self_correction": n_sc, "kept_normal": len(kept) - n_sc,
    })
    return out


def gsm8k(cfg, split: str) -> list[dict]:
    """Returns [{question, answer(float), id}] for split in {train, test}."""
    local = Path(cfg.data.download_dir) / f"gsm8k_{split}.jsonl"
    if not local.exists():
        _download(GSM8K_RAW.format(sha=cfg.data.gsm8k_sha, split=split), local)
    rows = []
    for i, r in enumerate(read_jsonl(local)):
        gold = r["answer"].split("####")[-1].strip().replace(",", "")
        rows.append({"id": f"{split}-{i}", "question": r["question"], "answer": float(gold)})
    return rows


GSM8K_SUFFIX = "\n\nSolve this step by step. End with a final line of the form \"The answer is: <number>\"."
_NUM = r"-?\$?\s?\d[\d,]*(?:\.\d+)?"


def gsm8k_prompt(question: str) -> str:
    return question.strip() + GSM8K_SUFFIX


def gsm8k_extract(text: str) -> float | None:
    m = re.findall(r"answer is:?\s*\**\s*(" + _NUM + ")", text, flags=re.I)
    candidates = m or re.findall(_NUM, text)
    if not candidates:
        return None
    s = candidates[-1].replace("$", "").replace(",", "").strip()
    try:
        return float(s)
    except ValueError:
        return None


def gsm8k_correct(text: str, gold: float) -> bool:
    pred = gsm8k_extract(text)
    return pred is not None and abs(pred - gold) < 1e-6
