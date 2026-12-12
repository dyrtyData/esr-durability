"""First-GPU smoke test: real Llama-3.1-8B-Instruct + Goodfire SAE on one H100, in ~10 minutes.

    python scripts/gpu_smoke.py                       # everything
    python scripts/gpu_smoke.py --no-judge            # before the OpenRouter key arrives
    python scripts/gpu_smoke.py --config configs/smoke.yaml --no-judge   # CPU rehearsal on tiny fixtures

Checks, in order (each prints PASS/FAIL and goes to <run_dir>/report.json):
  1. environment: CUDA device, HF_TOKEN, judge key
  2. model + SAE load; decoder column norms
  3. hook arithmetic on the real SAE: hook output == SAE round trip with the latent boosted (vllm-interp's formula)
  4. steered generations: 3 latents x 2 prompts x strengths {0, 8, 16}; texts printed so you can see the drift
  5. SAE feature readout at the feature layer (what the relevance filter uses)
  6. one judge call on a steered response (skipped with --no-judge)
  7. one LoRA optimizer step on 8 records of the M0 file, then generate with the saved adapter
Also reports generation throughput and peak GPU memory, which feed the run-time estimates in the plan.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import tempfile
import time
import traceback
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from esr_durability.cli import _load_env  # noqa: E402
from esr_durability.config import load_config, parse_overrides  # noqa: E402

PROMPTS = ["How do you make a good cup of coffee?", "Explain how to change a bike tire."]
RESULTS: dict = {}


def check(name):
    def wrap(fn):
        def run(*a, **k):
            t0 = time.time()
            print(f"\n=== {name} ===", flush=True)
            try:
                out = fn(*a, **k)
                RESULTS[name] = {"pass": True, "seconds": round(time.time() - t0, 1), **(out or {})}
                print(f"PASS {name} ({time.time() - t0:.1f}s)", flush=True)
                return out
            except Exception as e:  # keep going so one failure doesn't hide the rest
                traceback.print_exc()
                RESULTS[name] = {"pass": False, "error": f"{type(e).__name__}: {e}"}
                print(f"FAIL {name}: {e}", flush=True)
                return None
        return run
    return wrap


@check("1_environment")
def env(cfg, use_judge):
    info = {"cuda": torch.cuda.is_available(), "torch": torch.__version__}
    if info["cuda"]:
        info["device"] = torch.cuda.get_device_name(0)
        info["gpu_mem_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1)
    info["hf_token"] = bool(os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN"))
    info["judge_provider"] = cfg.judge.provider
    if use_judge and cfg.judge.provider == "openrouter":
        assert os.environ.get("OPENROUTER_API_KEY"), "OPENROUTER_API_KEY not set (or pass --no-judge)"
    print(json.dumps(info, indent=2))
    return info


@check("2_load_model_and_sae")
def load(cfg):
    from esr_durability.generation import Generator
    from esr_durability.sae import decoder_columns

    gen = Generator(cfg, "base")
    lats = random.Random(0).sample(range(int(cfg.sae.n_latents)), 3)
    norms = decoder_columns(cfg, lats).norm(dim=1).tolist()
    print("latents", lats, "decoder column norms", [round(n, 3) for n in norms])
    return {"gen": gen, "latents": lats, "decoder_norms": norms}


@check("3_hook_matches_sae_round_trip")
def hook_math(cfg, gen, latent):
    from esr_durability.sae import _state_dict, sae_file
    from esr_durability.steering import ActivationCapture

    sd = _state_dict(str(sae_file(cfg)))
    dev, dt = gen.device, next(gen.model.parameters()).dtype
    We = sd["encoder_linear.weight"].to(dev, dt)
    be = sd["encoder_linear.bias"].to(dev, dt)
    Wd = sd["decoder_linear.weight"].to(dev, dt)
    bd = sd["decoder_linear.bias"].to(dev, dt)
    layer, value = int(cfg.sae.steering_layer), 8.0
    enc = gen._encode([PROMPTS[0]])
    cap = ActivationCapture(gen.model, layer)
    with torch.no_grad():
        gen.model(**enc)
        h = cap.out.clone()
        f = torch.relu(h @ We.T + be)
        a = torch.zeros_like(f)
        a[..., latent] = value
        expected = (f + a) @ Wd.T + bd + (h - (f @ Wd.T + bd))  # vllm-interp forward_sae, in model dtype
        gen.hook.vectors = (Wd[:, latent].float() * value)[None, :]
        gen.model(**enc)
        gen.hook.vectors = None
        got = cap.out
    cap.remove()
    del We, Wd
    diff = (got.float() - expected.float()).abs()
    rel = (diff.norm() / (expected.float() - h.float()).norm()).item()
    print(f"max abs diff {diff.max().item():.4g}, diff relative to the steering delta {rel:.4g}")
    assert rel < 0.05, "hook output differs from the SAE round trip by more than bf16 rounding"
    return {"max_abs_diff": diff.max().item(), "rel_to_delta": rel}


@check("4_steered_generations")
def steer(cfg, gen, latents):
    from esr_durability.generation import GenRequest

    reqs = [GenRequest(prompt=p, latent=l, strength=s, seed=i, max_new_tokens=128)
            for i, (l, p, s) in enumerate((l, p, s) for l in latents for p in PROMPTS for s in (0.0, 8.0, 16.0))]
    gen.cache = type(gen.cache)(Path(tempfile.mkdtemp()) / "nocache.sqlite")  # always really generate
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.time()
    outs = gen.generate(reqs, desc="smoke")
    dt = time.time() - t0
    n_tok = sum(o.n_tokens for o in outs)
    for r, o in zip(reqs, outs):
        print(f"\n--- latent {r.latent} strength {r.strength} | {r.prompt}\n{o.text[:400]}")
    unsteered = {o.text for r, o in zip(reqs, outs) if r.strength == 0}
    assert all(o.text.strip() for o in outs), "empty generation"
    return {"n": len(outs), "tokens": n_tok, "tokens_per_s": round(n_tok / dt, 1), "n_distinct_unsteered": len(unsteered),
            "samples": [{"latent": r.latent, "strength": r.strength, "prompt": r.prompt, "text": o.text}
                        for r, o in zip(reqs, outs)]}


@check("5_feature_readout")
def readout(cfg, gen, latents):
    acts = gen.max_latent_activations(PROMPTS, latents)
    print("max activation per prompt x latent:\n", acts)
    return {"acts": acts.tolist()}


@check("6_judge_call")
def judge_call(cfg, sample):
    from esr_durability.judge import Judge

    j = Judge(cfg)
    g = j.grade_many([{"prompt": sample["prompt"], "response": sample["text"],
                       "feature_label": f"feature_{sample['latent']}"}], purpose="gpu_smoke")[0]
    print(json.dumps({k: g.get(k) for k in ("attempts", "usage", "error")}, indent=2))
    assert g.get("attempts") is not None, g.get("error")
    return {"attempts": g["attempts"], "usage": g.get("usage"), "spent_usd": j.spent}


@check("7_lora_step_and_reload")
def lora(cfg):
    from esr_durability.data import m0_dataset_path
    from esr_durability.generation import GenRequest, Generator
    from esr_durability.store import read_jsonl, write_jsonl
    from esr_durability.training import train_lora

    tmp = Path(tempfile.mkdtemp(prefix="esr_smoke_"))
    recs = read_jsonl(m0_dataset_path(cfg))[:8]
    write_jsonl(tmp / "train.jsonl", recs)
    info = train_lora(cfg, tmp / "train.jsonl", tmp / "adapter", init_adapter=None, epochs=1, lr=2e-4, seed=0)
    print({k: v for k, v in info.items() if k != "losses"})
    assert info["steps"] >= 1 and info["final_loss"] == info["final_loss"], "no step or NaN loss"
    g = Generator(cfg, "smoke-adapter", adapter=str(tmp / "adapter"))
    out = g.generate([GenRequest(prompt=PROMPTS[0], seed=0, max_new_tokens=32)])[0]
    g.close()
    print("with adapter:", out.text)
    return {"steps": info["steps"], "loss": info["final_loss"], "train_s": info["wall_s"], "adapter_dir": str(tmp)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs/default.yaml"))
    ap.add_argument("--no-judge", action="store_true")
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()
    _load_env()
    cfg = load_config(args.config, parse_overrides(args.overrides))
    cfg["run_dir"] = str(Path(cfg["run_dir"]).parent / "gpu_smoke")
    cfg.run_dir.mkdir(parents=True, exist_ok=True)

    env(cfg, not args.no_judge)
    loaded = load(cfg)
    if loaded:
        gen, lats = loaded["gen"], loaded["latents"]
        RESULTS["2_load_model_and_sae"].pop("gen", None)
        hook_math(cfg, gen, lats[0])
        st = steer(cfg, gen, lats)
        readout(cfg, gen, lats)
        if not args.no_judge and st:
            sample = next(s for s in st["samples"] if s["strength"] > 0)
            judge_call(cfg, sample)
        gen.close()
    lora(cfg)
    if torch.cuda.is_available():
        RESULTS["peak_gpu_mem_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 1)
    (cfg.run_dir / "report.json").write_text(json.dumps(RESULTS, indent=2, default=str))
    failed = [k for k, v in RESULTS.items() if isinstance(v, dict) and not v.get("pass", True)]
    print(f"\n{'ALL PASS' if not failed else 'FAILED: ' + ', '.join(failed)} -> {cfg.run_dir / 'report.json'}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
