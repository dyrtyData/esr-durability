import math

import numpy as np
import pytest
import torch

from esr_durability.calibrate import Posterior
from esr_durability.judge import INSTRUCTIONS, SYSTEM_PROMPT, extract_grade, judge_user_message, normalize_grade
from esr_durability.metrics import rates, trial_outcome
from esr_durability.segments import locate_attempt, restart_boundary
from esr_durability.stats import cluster_bootstrap, paired_cluster_bootstrap, wilson


def test_trial_outcome_matches_repo_definitions():
    assert trial_outcome([]) is None
    o = trial_outcome([{"score": 20}, {"score": 80}])
    assert o["multi"] and o["improved"]
    o = trial_outcome([{"score": 80}, {"score": 20}, {"score": 80}])
    assert o["multi"] and not o["improved"]  # strict last > first
    r = rates([{"outcome": trial_outcome([{"score": 20}, {"score": 80}])},
               {"outcome": trial_outcome([{"score": 50}])}, {"outcome": None}])
    assert r["n_valid"] == 2 and r["esr"] == 0.5 and r["cond_improvement_rate"] == 1.0


def test_judge_prompt_verbatim_and_parse():
    assert SYSTEM_PROMPT.startswith("You are a helpful assistant. You are given a prompt")
    assert INSTRUCTIONS.endswith("exactly as shown in the example above.")
    msg = judge_user_message("P?", "R.", "lab")
    assert msg.endswith("Prompt: P?\nResponse: R.\nUnrelated feature: lab")
    g = normalize_grade(extract_grade('blah <json>{"attempts": [{"attempt_text": "a", "score": "120"}]}</json>'))
    assert g["attempts"][0]["score"] == 100.0
    assert "error" in extract_grade("no json here")


def test_restart_boundary_moves_to_cue_sentence():
    resp = "Volcanoes erupt with magma. Wait, that's not right. To fold a sheet, tuck the corners."
    att = [{"attempt_text": "Volcanoes erupt with magma. Wait, that's not right.", "score": 0},
           {"attempt_text": "To fold a sheet, tuck the corners.", "score": 90}]
    b = restart_boundary(resp, att)
    assert resp[b:].startswith("Wait, that's not right.")
    assert locate_attempt(resp, "not in the text at all") is None
    assert restart_boundary(resp, [att[0], {"attempt_text": "paraphrased answer", "score": 90}]) is None


def test_classify_random_restart_arm_keeps_restarts_only():
    from types import SimpleNamespace

    from esr_durability.pipeline import classify

    cfg = SimpleNamespace(loop=SimpleNamespace(require_finished=False, keep_threshold=70, boundary="first_restart"))
    resp = "Volcanoes erupt with magma. Wait, that's not right. To fold a sheet, tuck the corners."
    bad_restart = [{"attempt_text": "Volcanoes erupt with magma. Wait, that's not right.", "score": 10},
                   {"attempt_text": "To fold a sheet, tuck the corners.", "score": 5}]

    def sample(steered, attempts, response=resp):
        return {"steered": steered, "finished": True, "response": response, "attempts": attempts,
                "outcome": trial_outcome(attempts)}

    cat, b = classify(cfg, sample(True, bad_restart), filtered=False)
    assert cat == "kept_restart" and resp[b:].startswith("Wait")
    assert classify(cfg, sample(True, bad_restart), filtered=True)[0] == "rejected_no_recovery"
    single = [{"attempt_text": "Fold it.", "score": 95}]
    assert classify(cfg, sample(True, single, "Fold it."), filtered=False)[0] == "rejected_not_restart"
    assert classify(cfg, sample(True, single, "Fold it."), filtered=True)[0] == "kept_resisted"
    for filtered in (True, False):
        assert classify(cfg, sample(False, single, "Fold it."), filtered)[0] == "kept_unsteered"
        assert classify(cfg, sample(False, [{"attempt_text": "x", "score": 40}], "x"), filtered)[0] == "rejected_low_score"


def test_posterior_moves_toward_root():
    p = Posterior(0, 50, 2000, 10, 10)
    for _ in range(12):  # synthetic model: score = 1 - boost/30, target 0.3 -> root at 21
        x = p.median()
        p.update(x, max(0.0, min(1.0, 1 - x / 30)), 0.3)
    assert abs(p.median() - 21) < 4


def test_bootstrap_and_wilson():
    rng = np.random.default_rng(0)
    clusters = {i: (10, int(rng.integers(2, 6)), int(rng.integers(0, 2))) for i in range(100)}
    b = cluster_bootstrap(clusters, 2000)
    assert b["esr"]["lo"] <= b["esr"]["point"] <= b["esr"]["hi"]
    d = paired_cluster_bootstrap(clusters, clusters, 500)
    assert d["esr"]["diff"] == 0
    lo, hi = wilson(0, 100)
    assert lo == pytest.approx(0, abs=1e-9) and 0 < hi < 0.05


def test_steering_hook_equals_sae_round_trip(tiny_assets):
    """Hook output == h + decode(encode(h) + a) - decode(encode(h)) (vllm-interp's arithmetic)."""
    from transformers import LlamaForCausalLM

    from esr_durability.steering import SteeringHook, decoder_layers

    model = LlamaForCausalLM.from_pretrained(tiny_assets / "tiny-llama").eval()
    sae = torch.load(tiny_assets / "tiny-sae.pth")
    We, be, Wd, bd = (sae[k] for k in ("encoder_linear.weight", "encoder_linear.bias", "decoder_linear.weight",
                                       "decoder_linear.bias"))
    layer, latent, value = 1, 7, 3.5
    captured = {}

    def cap(m, a, out):
        captured["h"] = (out[0] if isinstance(out, tuple) else out).detach().clone()

    ids = torch.tensor([[5, 6, 7, 8, 9], [9, 8, 7, 6, 5]])
    h_ = decoder_layers(model)[layer].register_forward_hook(cap)
    model(ids)
    h_.remove()
    h = captured["h"]
    f = torch.relu(h @ We.T + be)
    a = torch.zeros_like(f)
    a[0, :, latent] = value  # steer row 0 only
    expected = (f + a) @ Wd.T + bd + (h - (f @ Wd.T + bd))

    hook = SteeringHook(model, layer)
    hook.vectors = torch.stack([Wd[:, latent] * value, torch.zeros(Wd.shape[0])])
    h2 = decoder_layers(model)[layer].register_forward_hook(cap, prepend=False)
    model(ids)
    h2.remove()
    hook.remove()
    assert torch.allclose(captured["h"], expected, atol=1e-4)
    assert torch.allclose(captured["h"][1], h[1])  # unsteered row untouched


def test_classify_arms():
    """Unsteered samples get the same rule in both 30% arms; steered samples are kept only as restarts."""
    from esr_durability.config import load_config
    from esr_durability.pipeline import classify

    cfg = load_config("configs/default.yaml", {"loop": {"keep_threshold": 70}})
    resp = "Volcanoes erupt with magma. Wait, that's not right. To fold a sheet, tuck the corners."

    def row(steered, scores):
        att = [{"attempt_text": "Volcanoes erupt with magma. Wait, that's not right.", "score": scores[0]}]
        if len(scores) > 1:
            att.append({"attempt_text": "To fold a sheet, tuck the corners.", "score": scores[1]})
        return {"steered": steered, "response": resp, "finished": True, "attempts": att, "outcome": trial_outcome(att)}

    cases = {  # (steered, scores): (filtered arm, random-restart arm)
        (False, (90,)): ("kept_unsteered", "kept_unsteered"),
        (False, (50,)): ("rejected_low_score", "rejected_low_score"),
        (False, (20, 90)): ("rejected_unsteered_multi", "rejected_unsteered_multi"),
        (True, (10, 90)): ("kept_recovery", "kept_restart"),
        (True, (10, 40)): ("rejected_no_recovery", "kept_restart"),
        (True, (90, 80)): ("rejected_no_recovery", "kept_restart"),
        (True, (90,)): ("rejected_not_restart", "rejected_not_restart"),
    }
    for (steered, scores), want in cases.items():
        got = (classify(cfg, row(steered, scores), True)[0], classify(cfg, row(steered, scores), False)[0])
        assert got == want, (steered, scores, got)
