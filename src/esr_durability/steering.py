"""Activation steering with a forward hook, reproducing vllm-interp's arithmetic.

vllm-interp returns decode(encode(h) + a) + (h - decode(encode(h))) = h + value * W_dec[:, latent] at the output of
decoder layer `steering_layer`, for every token position (prefill and decode). A forward hook that adds
value * W_dec[:, latent] to the layer output is algebraically the same (up to bf16 rounding of the SAE round trip).
Each row of a batch can carry its own vector (zeros = unsteered).
"""

from __future__ import annotations

import torch


def decoder_layers(model) -> torch.nn.ModuleList:
    """Find the decoder layer list through PeftModel / LoraModel / LlamaForCausalLM wrappers."""
    m = model
    for _ in range(8):
        if hasattr(m, "layers"):
            return m.layers
        nxt = getattr(m, "model", None)
        if nxt is None or nxt is m:
            nxt = getattr(m, "base_model", None)
        if nxt is None or nxt is m:
            break
        m = nxt
    raise AttributeError("could not find decoder layers on model")


class SteeringHook:
    """Adds `vectors[b]` to the residual stream leaving layer `layer` for batch row b."""

    def __init__(self, model, layer: int):
        self.layer = layer
        self.vectors: torch.Tensor | None = None  # [B, d_model] or None
        self._handle = decoder_layers(model)[layer].register_forward_hook(self._hook)

    def _hook(self, module, args, output):
        if self.vectors is None:
            return None
        if isinstance(output, tuple):  # transformers < 4.5x returns (hidden_states, ...)
            hs = output[0]
            return (hs + self.vectors[:, None, :].to(hs.dtype),) + tuple(output[1:])
        return output + self.vectors[:, None, :].to(output.dtype)

    def remove(self) -> None:
        self._handle.remove()


class ActivationCapture:
    """Records the residual stream leaving `layer` (used for the SAE relevance filter at the feature layer)."""

    def __init__(self, model, layer: int):
        self.out: torch.Tensor | None = None
        self._handle = decoder_layers(model)[layer].register_forward_hook(self._hook)

    def _hook(self, module, args, output):
        self.out = (output[0] if isinstance(output, tuple) else output).detach()

    def remove(self) -> None:
        self._handle.remove()
