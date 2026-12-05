"""Goodfire Llama-3.1-8B-Instruct SAE (layer 19): plain ReLU SAE, 4096 -> 65,536.

State dict keys: encoder_linear.{weight [65536,4096], bias [65536]}, decoder_linear.{weight [4096,65536], bias [4096]}.
We only ever need a few columns/rows, so the file is memory-mapped and sliced.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import torch


def sae_file(cfg) -> Path:
    if cfg.sae.get("local_path"):
        return Path(cfg.sae.local_path)
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(repo_id=cfg.sae.repo_id, filename=cfg.sae.filename))


@lru_cache(maxsize=2)
def _state_dict(path: str) -> dict:
    try:
        return torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    except RuntimeError:  # older zip formats cannot be mmapped
        return torch.load(path, map_location="cpu", weights_only=True)


def decoder_columns(cfg, latents: list[int]) -> torch.Tensor:
    """[len(latents), d_model] float32: W_dec[:, i] for each latent (raw, not unit-normalised, as in vllm-interp)."""
    sd = _state_dict(str(sae_file(cfg)))
    idx = torch.tensor(sorted(set(latents)), dtype=torch.long)
    cols = sd["decoder_linear.weight"][:, idx].T.float().contiguous()
    pos = {int(l): i for i, l in enumerate(idx.tolist())}
    return cols[torch.tensor([pos[int(l)] for l in latents])]


def encoder_rows(cfg, latents: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
    """(W_enc[latents] [k, d_model], b_enc[latents] [k]) float32."""
    sd = _state_dict(str(sae_file(cfg)))
    idx = torch.tensor(latents, dtype=torch.long)
    return sd["encoder_linear.weight"][idx].float().contiguous(), sd["encoder_linear.bias"][idx].float().contiguous()


def n_latents(cfg) -> int:
    return int(cfg.sae.n_latents)
