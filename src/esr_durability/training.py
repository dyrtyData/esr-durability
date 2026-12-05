"""LoRA fine-tuning on two-segment masked records (loss only on `label: true` text).

Same recipe as the ESR authors' Axolotl config (r=32, alpha=16, dropout 0.05, all linear projections, lr 2e-4,
cosine schedule, 10 warmup steps, micro-batch 2 x grad-accum 4, no sample packing), written as a plain PyTorch loop
so training and steered inference share one environment. Differences from upstream: torch AdamW instead of
bitsandbytes 8-bit AdamW, and no 5% validation split.

`init_adapter=None` starts a fresh LoRA on the base model (M0); otherwise the given adapter is loaded trainable and
training continues it (loop rounds, adapter_mode=continue).
"""

from __future__ import annotations

import gc
import json
import logging
import math
import random
import time
from pathlib import Path

import torch

from .store import read_jsonl, write_json

log = logging.getLogger(__name__)


def tokenize_record(tok, record: dict, max_len: int) -> dict | None:
    ids, labels = [], []
    for seg in record["segments"]:
        t = tok(seg["text"], add_special_tokens=False)["input_ids"]
        ids += t
        labels += t if seg["label"] else [-100] * len(t)
    ids, labels = ids[:max_len], labels[:max_len]
    if all(l == -100 for l in labels):
        return None
    return {"input_ids": ids, "labels": labels}


def _collate(batch, pad_id):
    n = max(len(b["input_ids"]) for b in batch)
    ids = torch.full((len(batch), n), pad_id, dtype=torch.long)
    lab = torch.full((len(batch), n), -100, dtype=torch.long)
    att = torch.zeros((len(batch), n), dtype=torch.long)
    for i, b in enumerate(batch):
        k = len(b["input_ids"])
        ids[i, :k] = torch.tensor(b["input_ids"])
        lab[i, :k] = torch.tensor(b["labels"])
        att[i, :k] = 1
    return ids, lab, att


def train_lora(cfg, data_path, out_dir, init_adapter: str | None, epochs: int, lr: float, seed: int) -> dict:
    from peft import LoraConfig, get_peft_model

    from .generation import load_model

    out_dir = Path(out_dir)
    if (out_dir / "adapter_config.json").exists() and (out_dir / "train_log.json").exists():
        log.info("adapter exists at %s, skipping training", out_dir)
        return json.loads((out_dir / "train_log.json").read_text())
    T = cfg.train
    random.seed(seed)
    torch.manual_seed(seed)
    model, tok = load_model(cfg, adapter=init_adapter, trainable=True)
    if init_adapter is None:
        lcfg = LoraConfig(r=int(T.lora_r), lora_alpha=int(T.lora_alpha), lora_dropout=float(T.lora_dropout),
                          target_modules=list(T.target_modules), bias="none", task_type="CAUSAL_LM")
        model = get_peft_model(model, lcfg)
    if T.get("gradient_checkpointing"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    model.train()
    device = next(model.parameters()).device

    records = read_jsonl(data_path)
    data = [x for x in (tokenize_record(tok, r, int(T.max_seq_len)) for r in records) if x]
    mb, ga = int(T.micro_batch_size), int(T.grad_accum)
    steps_per_epoch = math.ceil(len(data) / (mb * ga))
    total = max(1, steps_per_epoch * epochs)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    warm = int(T.warmup_steps)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    rng = random.Random(seed)
    losses, step, t0 = [], 0, time.time()
    for ep in range(epochs):
        order = list(range(len(data)))
        rng.shuffle(order)
        micro = [order[i:i + mb] for i in range(0, len(order), mb)]
        for j in range(0, len(micro), ga):
            group = micro[j:j + ga]
            n_tok = sum(sum(1 for l in data[i]["labels"] if l != -100) for g in group for i in g)
            acc = 0.0
            for g in group:
                ids, lab, att = _collate([data[i] for i in g], tok.pad_token_id)
                ids, lab, att = ids.to(device), lab.to(device), att.to(device)
                logits = model(input_ids=ids, attention_mask=att).logits[:, :-1].float()
                tgt = lab[:, 1:]
                loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1),
                                                         ignore_index=-100, reduction="sum") / max(1, n_tok)
                loss.backward()
                acc += loss.item()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            losses.append({"step": step, "epoch": ep, "loss": acc, "lr": sched.get_last_lr()[0]})
            if step % 10 == 0:
                log.info("step %d/%d loss %.4f", step, total, acc)
            step += 1
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    info = {"n_records": len(records), "n_used": len(data), "epochs": epochs, "lr": lr, "steps": step,
            "init_adapter": init_adapter, "seed": seed, "final_loss": losses[-1]["loss"] if losses else None,
            "wall_s": round(time.time() - t0, 1), "losses": losses}
    write_json(out_dir / "train_log.json", info)
    del model, opt
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return info


def merge_adapter(cfg, adapter: str, out_dir) -> Path:
    """Merge base + adapter into a bf16 checkpoint (needed by the vllm_interp backend and lm-eval with vLLM)."""
    from .generation import load_model

    out_dir = Path(out_dir)
    if (out_dir / "config.json").exists():
        return out_dir
    model, tok = load_model(cfg, adapter=adapter, trainable=False)
    model.save_pretrained(out_dir, safe_serialization=True)
    tok.save_pretrained(out_dir)
    del model
    gc.collect()
    return out_dir
