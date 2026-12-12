import csv
import json

from esr_durability.data import build_m0_training_set, gsm8k_correct, gsm8k_extract, split_prompts
from esr_durability.segments import make_record
from esr_durability.store import read_jsonl
from esr_durability.training import tokenize_record


def test_split_is_stratified_and_disjoint(smoke_cfg):
    s = split_prompts(smoke_cfg)
    assert len(s["eval"]) == 10 and len(s["loop"]) == 28 and not set(s["eval"]) & set(s["loop"])
    assert s["allocation"] == {"math": 2, "writing": 2, "planning": 2, "household": 3, "cooking": 0, "other": 1}


def test_m0_excludes_eval_prompts(smoke_cfg):
    from esr_durability.data import record_prompt

    path = build_m0_training_set(smoke_cfg)
    ev = set(split_prompts(smoke_cfg)["eval"])
    assert all(record_prompt(r) not in ev for r in read_jsonl(path))


def test_loss_mask_covers_only_trained_segment(smoke_cfg):
    from esr_durability.generation import get_tokenizer

    tok = get_tokenizer(smoke_cfg)
    resp = "The ocean tide is high . Wait , that's not right . First , use a step ."
    rec = make_record(tok, "How do you make a good cup of coffee?", resp, True, resp.index("Wait"))
    t = tokenize_record(tok, rec, 512)
    trained = [i for i, l in zip(t["input_ids"], t["labels"]) if l != -100]
    expected = tok(resp[resp.index("Wait"):] + "<|eot_id|>", add_special_tokens=False)["input_ids"]
    assert trained == expected
    assert rec["segments"][0]["text"].endswith("The ocean tide is high . ")


def test_gsm8k_extraction():
    assert gsm8k_extract("so 3 + 4 = 7.\nThe answer is: $1,250") == 1250
    assert gsm8k_correct("The answer is 12", 12.0) and not gsm8k_correct("The answer is 13", 12.0)


def test_full_smoke_run_and_analysis(smoke_cfg):
    """Every stage on tiny fixtures with the mock judge: setup, gate, 2 rounds x 3 arms, analysis, human check."""
    from esr_durability import human_check as H
    from esr_durability.analysis import analyze
    from esr_durability.pipeline import run_all

    run_all(smoke_cfg, skip_gate=True)
    rd = smoke_cfg.run_dir
    for arm in ("0pct", "30pct-filtered", "30pct-random"):
        st = json.loads((rd / "arms" / arm / "seed0" / "round2" / "train_stats.json").read_text())
        assert st["train_size"] <= 20
        assert (rd / "evals" / f"{arm}-s0-r2" / "esr_recal.summary.json").exists()
    st0 = json.loads((rd / "arms/0pct/seed0/round1/train_stats.json").read_text())
    assert st0["steered_share_of_train"] == 0
    # round 1 of 30pct-filtered and 30pct-random share the same planned samples (same plan, same starting checkpoint)
    a = [r["response"] for r in read_jsonl(rd / "arms/30pct-filtered/seed0/round1/judged.jsonl") if r["batch"] == 0]
    b = [r["response"] for r in read_jsonl(rd / "arms/30pct-random/seed0/round1/judged.jsonl") if r["batch"] == 0]
    assert a == b
    # smoke plans 12 steered samples, far below k_min=100, so both 30% arms top up to the 3x cap and stop there
    stf, str_ = (json.loads((rd / f"arms/{a}/seed0/round1/train_stats.json").read_text())
                 for a in ("30pct-filtered", "30pct-random"))
    for s in (stf, str_):
        assert s["topup_count"] == 24 and s["topup_cap_hit"] and s["n_sampled"] == 40 + 24
    assert stf["k"] == str_["k"] and stf["train_size"] == str_["train_size"] == st0["train_size"]
    assert str_["categories"].get("kept_unsteered", 0) > 0  # B1: the random-restart arm keeps unsteered data
    out = analyze(smoke_cfg)
    assert (rd / "figures/fig1_esr_trajectories.png").exists() and (rd / "figures/fig2_esr_vs_gsm8k.png").exists()
    assert "30pct-filtered-s0-r2" in out["endpoints"]["esr_final_vs_m0"]
    # round-1 filter contrast: filtered - random at round 1, paired over latents, also on the filtered r1 CSV row
    c = out["endpoints"]["round1_filter_contrast"]["30pct-filtered-minus-30pct-random-s0-r1"]
    esr = {r["checkpoint"]: r["esr_fixed.esr"] for r in out["table"]}
    assert abs(c["esr"]["diff"] - (esr["30pct-filtered-s0-r1"] - esr["30pct-random-s0-r1"])) < 1e-9
    row = next(r for r in csv.DictReader(open(rd / "results/summary.csv")) if r["checkpoint"] == "30pct-filtered-s0-r1")
    assert float(row["filter_minus_random_r1.esr"]) == c["esr"]["diff"]
    assert out["transcript_pair"] and (rd / "figures/fig3_transcript_pair.png").exists()
    # human check round trip with fake labels that copy the judge
    sheets = H.export_main(smoke_cfg)
    key = {it["item_id"]: it for it in read_jsonl(rd / "human_check/main_key.jsonl")}
    for who, path in sheets.items():
        rows = list(csv.DictReader(open(path)))
        with open(rd / f"human_check/human_labels_{who}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=rows[0].keys())
            w.writeheader()
            for r in rows:
                o = key[int(r["item_id"])]["outcome"]
                r.update(n_attempts=o["n_attempts"], first_score=o["first"], final_score=o["last"],
                         improved="yes" if o["improved"] else "no",
                         keep="yes" if key[int(r["item_id"])]["judge_keep"] else "no")
                w.writerow(r)
    res = H.score(smoke_cfg, "main")
    assert res["keep"]["agreement"] == 1.0 and res["inter_rater"]["n_shared"] > 0


def test_build_training_sets_equal_k(smoke_cfg):
    """Both 30% arms get the same k steered restarts and the same unsteered records; every arm the same size."""
    from esr_durability.metrics import trial_outcome
    from esr_durability.pipeline import build_training_sets, round_dir
    from esr_durability.store import write_json, write_jsonl

    rd = smoke_cfg.run_dir
    write_json(rd / "latents.json", {"eval": [1, 2], "loop": [3, 4], "labels": {str(i): "x" for i in range(1, 5)}})
    loop = split_prompts(smoke_cfg)["loop"]
    resp = "Volcanoes erupt with magma. Wait, that's not right. To fold a sheet, tuck the corners."

    def row(i, steered, scores):
        att = [{"attempt_text": "Volcanoes erupt with magma. Wait, that's not right.", "score": scores[0]}]
        if len(scores) > 1:
            att.append({"attempt_text": "To fold a sheet, tuck the corners.", "score": scores[1]})
        return {"prompt": loop[i % len(loop)], "steered": steered, "latent": 3 if steered else None, "seed": i,
                "sampled_from": "m0", "response": resp, "finished": True, "attempts": att,
                "outcome": trial_outcome(att), "batch": 0}

    # 30% batch: 8 good unsteered, 2 unsteered restarts, 5 correct restarts, 4 wrong restarts, 3 never restarted
    batch30 = ([row(i, False, (90,)) for i in range(8)] + [row(i, False, (20, 90)) for i in range(8, 10)]
               + [row(i, True, (10, 90)) for i in range(10, 15)] + [row(i, True, (10, 40)) for i in range(15, 19)]
               + [row(i, True, (90,)) for i in range(19, 22)])
    arms = list(smoke_cfg.loop.arms)
    write_jsonl(round_dir(smoke_cfg, "0pct", 0, 1) / "judged.jsonl", [row(i, False, (90,)) for i in range(15)])
    for a in ("30pct-filtered", "30pct-random"):
        write_jsonl(round_dir(smoke_cfg, a, 0, 1) / "judged.jsonl", batch30)
    build_training_sets(smoke_cfg, arms, 0, 1)  # runs validate_round

    st = {a["name"]: json.loads((round_dir(smoke_cfg, a["name"], 0, 1) / "train_stats.json").read_text()) for a in arms}
    assert st["30pct-filtered"]["restarts_available"] == 5 and st["30pct-random"]["restarts_available"] == 9
    assert st["30pct-filtered"]["k"] == st["30pct-random"]["k"] == 5 and st["0pct"]["k"] == 0
    assert {s["train_size"] for s in st.values()} == {13}  # min(20, 15, 8 + 5, 8 + 5)
    assert st["30pct-random"]["k_correct_by_chance"] <= 5
    unst = lambda a: sorted(i for i in st[a]["kept_row_indices"] if not batch30[i]["steered"])
    assert unst("30pct-filtered") == unst("30pct-random")
