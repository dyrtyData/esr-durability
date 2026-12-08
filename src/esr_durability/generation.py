"""Batched generation with optional per-row SAE steering (transformers backend).

One `Generator` holds one checkpoint (base + optional LoRA adapter, merged in memory) for its lifetime.
Generations are cached by (checkpoint_id, adapter weights hash, request) so a crashed stage resumes without regenerating, and
arms that share a starting checkpoint (round 1 of 30pct-filtered and 30pct-random) share samples.
"""

from __future__ import annotations

import gc
import hashlib
import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch

from .steering import ActivationCapture, SteeringHook
from .store import KVCache, adapter_fingerprint

log = logging.getLogger(__name__)


@dataclass
class GenRequest:
    prompt: str                      # user message (chat template applied by the generator)
    latent: int | None = None        # SAE latent to steer with; None = unsteered
    strength: float = 0.0
    seed: int = 0
    max_new_tokens: int = 512
    temperature: float | None = None  # None -> config default; 0 -> greedy
    meta: dict = field(default_factory=dict)  # carried through, not part of the cache key

    def key(self, checkpoint_id: str, gen_cfg: dict) -> str:
        d = asdict(self)
        d.pop("meta")
        d["strength"] = round(float(d["strength"]), 4)
        payload = json.dumps({"ckpt": checkpoint_id, "req": d, "gen": gen_cfg}, sort_keys=True)
        return hashlib.sha256(payload.encode()).hexdigest()


@dataclass
class GenResult:
    text: str
    finished: bool        # ended with an EOS token rather than hitting max_new_tokens
    n_tokens: int


def _dtype(name: str):
    return {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[name]


_TOKENIZERS: dict = {}


def get_tokenizer(cfg):
    from transformers import AutoTokenizer

    name = cfg.model.base
    if name not in _TOKENIZERS:
        tok = AutoTokenizer.from_pretrained(name)
        if tok.pad_token is None:
            vocab = tok.get_vocab()
            tok.pad_token = "<|finetune_right_pad_id|>" if "<|finetune_right_pad_id|>" in vocab else tok.eos_token
        _TOKENIZERS[name] = tok
    return _TOKENIZERS[name]


def load_model(cfg, adapter: str | None = None, trainable: bool = False):
    """Load base model (+ adapter). For inference the adapter is merged; for training it stays a PeftModel."""
    from transformers import AutoModelForCausalLM

    device = "cuda" if torch.cuda.is_available() else "cpu"
    # The cuDNN SDPA backend builds a plan per new attention shape; decoding grows the KV length every step, so
    # unseen shapes ran at ~300 ms/step vs ~20 ms with flash/efficient SDPA (H100, torch 2.11).
    torch.backends.cuda.enable_cudnn_sdp(False)
    tok = get_tokenizer(cfg)
    model = AutoModelForCausalLM.from_pretrained(
        cfg.model.base, dtype=_dtype(cfg.model.dtype), attn_implementation=cfg.model.get("attn_implementation", "sdpa")
    ).to(device)
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter, is_trainable=trainable)
        if not trainable:
            model = model.merge_and_unload()
    return model, tok


class Generator:
    def __init__(self, cfg, checkpoint_id: str, adapter: str | None = None, cache: KVCache | None = None):
        self.cfg = cfg
        self.checkpoint_id = checkpoint_id
        self.cache_id = f"{checkpoint_id}@{adapter_fingerprint(adapter)}"
        self.adapter = adapter
        self.model, self.tok = load_model(cfg, adapter)
        self.model.eval()
        self.device = next(self.model.parameters()).device
        self.hook = SteeringHook(self.model, int(cfg.sae.steering_layer))
        self.cache = cache if cache is not None else KVCache(cfg.run_dir / "cache" / "generations.sqlite")
        self._dec: dict[int, torch.Tensor] = {}
        g = cfg.generation
        self.gen_cfg = {
            "temperature": g.temperature, "top_p": g.top_p, "repetition_penalty": g.repetition_penalty,
            "steering_layer": int(cfg.sae.steering_layer), "base": cfg.model.base,
        }
        eos = self.model.generation_config.eos_token_id
        self.eos_ids = set(eos if isinstance(eos, list) else [eos]) | {self.tok.eos_token_id}
        self.eos_ids.discard(None)

    # -- steering vectors -------------------------------------------------------------------------
    def _vectors(self, reqs: list[GenRequest]) -> torch.Tensor | None:
        if all(r.latent is None or r.strength == 0 for r in reqs):
            return None
        need = [r.latent for r in reqs if r.latent is not None and r.latent not in self._dec]
        if need:
            from .sae import decoder_columns

            cols = decoder_columns(self.cfg, need)
            for l, c in zip(need, cols):
                self._dec[l] = c.to(self.device)
        d = int(self.cfg.sae.d_model)
        rows = []
        for r in reqs:
            if r.latent is None or r.strength == 0:
                rows.append(torch.zeros(d, device=self.device))
            else:
                rows.append(self._dec[r.latent] * float(r.strength))
        return torch.stack(rows)

    def _encode(self, prompts: list[str], add_generation_prompt: bool = True):
        texts = [
            self.tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                         add_generation_prompt=add_generation_prompt)
            for p in prompts
        ]
        self.tok.padding_side = "left"
        return self.tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(self.device)

    # -- generation -------------------------------------------------------------------------------
    @torch.no_grad()
    def _generate_batch(self, reqs: list[GenRequest]) -> list[GenResult]:
        enc = self._encode([r.prompt for r in reqs])
        temp = reqs[0].temperature if reqs[0].temperature is not None else self.cfg.generation.temperature
        seed = int(hashlib.sha256(json.dumps([r.seed for r in reqs]).encode()).hexdigest()[:8], 16)
        torch.manual_seed(seed)
        kwargs = dict(max_new_tokens=reqs[0].max_new_tokens, pad_token_id=self.tok.pad_token_id,
                      repetition_penalty=self.cfg.generation.repetition_penalty)
        if temp and temp > 0:
            kwargs.update(do_sample=True, temperature=temp, top_p=self.cfg.generation.top_p)
        else:
            kwargs.update(do_sample=False, temperature=None, top_p=None)
        self.hook.vectors = self._vectors(reqs)
        try:
            out = self.model.generate(**enc, **kwargs)
        finally:
            self.hook.vectors = None
        new = out[:, enc["input_ids"].shape[1]:]
        results = []
        for row in new.tolist():
            ended = [i for i, t in enumerate(row) if t in self.eos_ids]
            cut = ended[0] if ended else len(row)
            text = self.tok.decode(row[:cut], skip_special_tokens=True)
            results.append(GenResult(text=text, finished=bool(ended), n_tokens=cut))
        return results

    def generate(self, reqs: list[GenRequest], batch_size: int | None = None, desc: str = "gen") -> list[GenResult]:
        bs = batch_size or int(self.cfg.generation.batch_size)
        keys = [r.key(self.cache_id, self.gen_cfg) for r in reqs]
        results: list[GenResult | None] = [None] * len(reqs)
        todo = []
        for i, k in enumerate(keys):
            hit = self.cache.get(k)
            if hit is not None:
                results[i] = GenResult(**hit)
            else:
                todo.append(i)
        # group by (max_new_tokens, temperature) and sort by prompt length to limit padding
        todo.sort(key=lambda i: (reqs[i].max_new_tokens, str(reqs[i].temperature), len(reqs[i].prompt)))
        from tqdm import tqdm

        batches = []
        cur: list[int] = []
        for i in todo:
            if cur and (len(cur) >= bs or (reqs[cur[0]].max_new_tokens, reqs[cur[0]].temperature)
                        != (reqs[i].max_new_tokens, reqs[i].temperature)):
                batches.append(cur)
                cur = []
            cur.append(i)
        if cur:
            batches.append(cur)
        for b in tqdm(batches, desc=f"{desc} [{self.checkpoint_id}]", disable=not batches):
            outs = self._generate_batch([reqs[i] for i in b])
            for i, o in zip(b, outs):
                results[i] = o
                self.cache.set(keys[i], asdict(o))
        return results  # type: ignore[return-value]

    # -- SAE readout for the relevance filter -----------------------------------------------------
    @torch.no_grad()
    def max_latent_activations(self, prompts: list[str], latents: list[int], chunk: int = 4096) -> torch.Tensor:
        """[n_prompts, n_latents] max over prompt positions of relu(W_enc h + b) at the feature layer.

        Mirrors upstream relevance filtering: chat template without generation prompt, unsteered.
        """
        from .sae import encoder_rows

        cap = ActivationCapture(self.model, int(self.cfg.sae.feature_layer))
        out = torch.zeros(len(prompts), len(latents))
        try:
            for pi, p in enumerate(prompts):
                enc = self._encode([p], add_generation_prompt=False)
                self.model(**enc)
                h = cap.out[0].float()  # [T, d]
                for s in range(0, len(latents), chunk):
                    W, b = encoder_rows(self.cfg, latents[s:s + chunk])
                    acts = torch.relu(h @ W.to(h.device).T + b.to(h.device))
                    out[pi, s:s + chunk] = acts.max(dim=0).values.cpu()
        finally:
            cap.remove()
        return out

    def close(self) -> None:
        self.hook.remove()
        del self.model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
