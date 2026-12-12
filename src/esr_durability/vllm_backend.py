"""EXPERIMENTAL, UNTESTED: generation through the vllm-interp fork (agencyenterprise/vllm-interp).

Written against the fork's API as the ESR repo's `vllm_engine.py` @ 4e97af9 uses it (AsyncLLMEngine with
`steering_layer`/`feature_layer`/`sae_name`/`sae_filepath` engine args and per-request `InterventionInputs`).
Use it only after the install spike succeeds, and check it against the hf backend on a fixed prompt first
(`esr compare-backends`). Same interface as generation.Generator for generate(); the relevance filter
(max_latent_activations) always runs through the hf backend.

Differences from ESR's wrapper, on purpose: no extra `[128000, 128006, 78191, 128007]` tokens are appended after the
chat template (ESR appends them when 'llama' is in the model path), and the repetition penalty comes from our config.
"""

from __future__ import annotations

import asyncio
import gc
import uuid
from dataclasses import asdict
from pathlib import Path

import torch

from .generation import GenRequest, GenResult
from .store import KVCache, adapter_fingerprint


class VLLMInterpGenerator:
    def __init__(self, cfg, checkpoint_id: str, adapter: str | None = None, cache: KVCache | None = None):
        from vllm import AsyncEngineArgs, AsyncLLMEngine  # the fork

        from .training import merge_adapter

        self.cfg = cfg
        self.checkpoint_id = checkpoint_id
        self.cache_id = f"{checkpoint_id}@{adapter_fingerprint(adapter)}"
        model_path = cfg.model.base
        if adapter:
            model_path = str(merge_adapter(cfg, adapter, Path(adapter).parent / "merged"))
        args = dict(
            model=model_path, dtype=torch.bfloat16, enforce_eager=True, gpu_memory_utilization=0.90,
            max_model_len=4096, tensor_parallel_size=1, enable_prefix_caching=False, steering_scale_factor=0,
            steering_layer=int(cfg.sae.steering_layer), feature_layer=int(cfg.sae.feature_layer), quantization=None,
            sae_name=cfg.sae.repo_id, sae_filepath=cfg.sae.filename, hidden_size=int(cfg.sae.d_model),
            sae_expansion_factor=int(cfg.sae.n_latents) // int(cfg.sae.d_model),
        )
        self.loop = asyncio.new_event_loop()  # one persistent loop: the engine's output handler binds to it
        asyncio.set_event_loop(self.loop)
        self.engine = AsyncLLMEngine.from_engine_args(AsyncEngineArgs(**args))
        from .generation import get_tokenizer

        self.tok = get_tokenizer(cfg)
        self.cache = cache if cache is not None else KVCache(cfg.run_dir / "cache" / "generations.sqlite")
        g = cfg.generation
        self.gen_cfg = {"temperature": g.temperature, "top_p": g.top_p, "repetition_penalty": g.repetition_penalty,
                        "steering_layer": int(cfg.sae.steering_layer), "base": cfg.model.base}

    async def _one(self, r: GenRequest) -> GenResult:
        from vllm import SamplingParams
        from vllm.inputs.data import InterventionInputs, TokenInputs

        ids = self.tok.apply_chat_template([{"role": "user", "content": r.prompt}], add_generation_prompt=True)
        temp = r.temperature if r.temperature is not None else self.cfg.generation.temperature
        sp = SamplingParams(temperature=temp, top_p=self.cfg.generation.top_p, max_tokens=r.max_new_tokens,
                            repetition_penalty=self.cfg.generation.repetition_penalty, seed=r.seed)
        iv = None
        if r.latent is not None and r.strength:
            iv = InterventionInputs(intervention=[{"feature_id": int(r.latent), "value": float(r.strength)}])
        final = None
        async for out in self.engine.generate(prompt=TokenInputs(prompt_token_ids=ids), sampling_params=sp,
                                              request_id=str(uuid.uuid4()), interventions=iv, is_feature_decode=False):
            final = out
        o = final.outputs[0]
        return GenResult(text=o.text, finished=o.finish_reason == "stop", n_tokens=len(o.token_ids))

    async def _many(self, reqs):
        return await asyncio.gather(*(self._one(r) for r in reqs))

    def generate(self, reqs: list[GenRequest], batch_size: int | None = None, desc: str = "gen") -> list[GenResult]:
        keys = [r.key(self.cache_id, self.gen_cfg) for r in reqs]
        results: list = [None] * len(reqs)
        todo = []
        for i, k in enumerate(keys):
            hit = self.cache.get(k)
            if hit is not None:
                results[i] = GenResult(**hit)
            else:
                todo.append(i)
        outs = self.loop.run_until_complete(self._many([reqs[i] for i in todo])) if todo else []
        for i, o in zip(todo, outs):
            results[i] = o
            self.cache.set(keys[i], asdict(o))
        return results

    def max_latent_activations(self, *a, **k):
        raise NotImplementedError("relevance filter runs on the hf backend")

    def close(self) -> None:
        try:
            self.engine.shutdown()
        except Exception:
            pass
        del self.engine
        self.loop.close()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
