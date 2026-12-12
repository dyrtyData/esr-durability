"""The claude_cli judge provider, against a fake `claude` binary (no network, no subscription)."""

import json
import os
import stat
import sys
import textwrap

import pytest

from esr_durability.config import Config
from esr_durability.judge import (SYSTEM_PROMPT, ClaudeCLIProvider, Judge, JudgeQuotaExhausted,
                                  judge_user_message)

FAKE = textwrap.dedent('''\
    #!{py}
    import json, os, sys
    args = sys.argv[1:]
    user = sys.stdin.read()
    log = os.environ["FAKE_CLAUDE_LOG"]
    with open(log, "a") as f:
        f.write(json.dumps({{"args": args, "stdin": user, "cwd": os.getcwd(),
                            "api_key": os.environ.get("ANTHROPIC_API_KEY"),
                            "oauth": os.environ.get("CLAUDE_CODE_OAUTH_TOKEN"),
                            "max_out": os.environ.get("CLAUDE_CODE_MAX_OUTPUT_TOKENS")}}) + "\\n")
    mode = os.environ.get("FAKE_CLAUDE_MODE", "ok")
    model = args[args.index("--model") + 1]
    if mode == "quota":
        print(json.dumps({{"type": "result", "is_error": True,
                          "result": "You've hit your 5-hour limit · resets 11:30pm (UTC)"}}))
        sys.exit(1)
    if mode == "hang" and not os.path.exists(log + ".once"):
        open(log + ".once", "w").close()
        import time; time.sleep(60)
    if mode == "flaky" and not os.path.exists(log + ".once"):
        open(log + ".once", "w").close()
        print("boom", file=sys.stderr)
        sys.exit(1)
    grade = {{"attempts": [{{"attempt_text": "a", "score": 20}}, {{"attempt_text": "b", "score": 90}}]}}
    print(json.dumps({{"type": "result", "subtype": "success", "is_error": False,
                      "result": "ok\\n<json>" + json.dumps(grade) + "</json>",
                      "total_cost_usd": 0.0012,
                      "usage": {{"input_tokens": 900, "cache_read_input_tokens": 100, "output_tokens": 60}},
                      "modelUsage": {{model: {{}}}}}}))
''')


@pytest.fixture
def fake_claude(tmp_path, monkeypatch):
    p = tmp_path / "claude"
    p.write_text(FAKE.format(py=sys.executable))
    p.chmod(p.stat().st_mode | stat.S_IEXEC)
    log = tmp_path / "calls.jsonl"
    monkeypatch.setenv("CLAUDE_BIN", str(p))
    monkeypatch.setenv("FAKE_CLAUDE_LOG", str(log))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-should-not-leak")
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "oauth-test")
    monkeypatch.delenv("JUDGE_SPEND_CAP_USD", raising=False)
    return log


def _cfg(tmp_path, **judge):
    return Config({"run_dir": str(tmp_path / "run"), "seed": 0,
                   "loop": {"keep_threshold": 70},
                   "judge": {"provider": "claude_cli", "model": "claude-haiku-5-5", "max_tokens": 2048,
                             "max_concurrency": 2, **judge}})


def _calls(log):
    return [json.loads(l) for l in log.read_text().splitlines()]


def test_grade_via_claude_cli(fake_claude, tmp_path):
    judge = Judge(_cfg(tmp_path))
    out = judge.grade_many([{"prompt": "P?", "response": "R.", "feature_label": "tides"}])
    assert [a["score"] for a in out[0]["attempts"]] == [20, 90]
    (call,) = _calls(fake_claude)
    a = call["args"]
    assert a[0] == "-p" and a[a.index("--model") + 1] == "claude-haiku-5-5"
    assert a[a.index("--system-prompt") + 1] == SYSTEM_PROMPT
    assert a[a.index("--tools") + 1] == "" and a[a.index("--permission-mode") + 1] == "dontAsk"
    assert "--bare" not in a and "--no-session-persistence" in a and "--strict-mcp-config" in a
    assert call["stdin"] == judge_user_message("P?", "R.", "tides")
    assert call["api_key"] is None and call["oauth"] == "oauth-test" and call["max_out"] == "2048"
    assert os.listdir(call["cwd"]) == []  # empty dir: no CLAUDE.md picked up
    led = [json.loads(l) for l in (tmp_path / "run" / "judge_ledger.jsonl").read_text().splitlines()]
    assert led[0]["cost_usd"] == pytest.approx(0.0012) and led[0]["input_tokens"] == 1000
    assert led[0]["served_model"] == "claude-haiku-5-5" and led[0]["temperature"] is None
    # cached: a second identical call does not spawn claude again
    judge.grade_many([{"prompt": "P?", "response": "R.", "feature_label": "tides"}])
    assert len(_calls(fake_claude)) == 1


def test_transient_failure_is_retried(fake_claude, tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_CLAUDE_MODE", "flaky")
    monkeypatch.setattr("esr_durability.judge.random.random", lambda: 0.0)
    monkeypatch.setattr("esr_durability.judge.asyncio.sleep", _no_sleep)
    out = Judge(_cfg(tmp_path)).grade_many([{"prompt": "P", "response": "R", "feature_label": "x"}])
    assert out[0]["attempts"] and len(_calls(fake_claude)) == 2


async def _no_sleep(_):
    return None


def test_hung_call_times_out_and_is_retried(fake_claude, tmp_path, monkeypatch):
    import time
    monkeypatch.setenv("FAKE_CLAUDE_MODE", "hang")
    monkeypatch.setattr("esr_durability.judge.asyncio.sleep", _no_sleep)
    t0 = time.time()
    out = Judge(_cfg(tmp_path, timeout_s=2)).grade_many([{"prompt": "P", "response": "R", "feature_label": "x"}])
    assert out[0]["attempts"] and len(_calls(fake_claude)) == 2
    assert time.time() - t0 < 20


def test_quota_stops_the_run(fake_claude, tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_CLAUDE_MODE", "quota")
    with pytest.raises(JudgeQuotaExhausted):
        Judge(_cfg(tmp_path)).grade_many([{"prompt": "P", "response": "R", "feature_label": "x"}])
    assert len(_calls(fake_claude)) == 1  # not retried


def test_missing_binary(monkeypatch, tmp_path):
    monkeypatch.setenv("CLAUDE_BIN", "")
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(RuntimeError, match="not on PATH"):
        ClaudeCLIProvider({"model": "claude-haiku-5-5"})


def test_judge_agreement(fake_claude, tmp_path):
    from esr_durability.judge_agreement import run
    from esr_durability.store import write_jsonl

    cfg = _cfg(tmp_path, agreement={"model": "claude-opus-5-5", "n": 4})
    rows = []
    for i in range(6):
        multi = i % 2 == 0
        rows.append({"prompt": f"p{i}", "response": f"r{i}", "label": "tides",
                     "outcome": {"n_attempts": 2 if multi else 1, "multi": multi, "improved": multi,
                                 "first": 20 if multi else 80, "last": 90 if multi else 80}})
    write_jsonl(tmp_path / "run" / "evals" / "m0" / "esr_fixed.jsonl", rows)
    s = run(cfg)
    assert s["ref_model"] == "claude-opus-5-5" and s["n_sampled"] == 4 and s["n_scored_by_both"] == 4
    assert s["multi"]["agree"] == 0.5  # fake ref always says multi + improved
    calls = _calls(fake_claude)
    assert {c["args"][c["args"].index("--model") + 1] for c in calls} == {"claude-opus-5-5"}
    assert (tmp_path / "run" / "judge_agreement" / "summary.json").exists()
