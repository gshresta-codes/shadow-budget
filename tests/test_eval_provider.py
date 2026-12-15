"""Provider-aware agent eval: selection, cost, naming, judge, early stop and error rows. No network."""
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "evals"))
import run_eval  # noqa: E402

from shadow_budget import agent  # noqa: E402
from shadow_budget import openai_compat as oc  # noqa: E402
from shadow_budget.openai_compat import DailyLimitError  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
CASES = [json.loads(x) for x in (ROOT / "evals" / "cases.jsonl").read_text().splitlines() if x.strip()]
CATEGORIES = sorted({c["category"] for c in CASES})


def fake_result(question, **kw):
    return agent.AgentResult(question=question, answer="I could not find that in the dataset.",
                             model="served-model", provider=kw.get("provider", "anthropic"),
                             input_tokens=100, output_tokens=20, seconds=0.1, stop_reason="end_turn")


@pytest.fixture
def calls(monkeypatch):
    seen = []

    def ask(question, **kw):
        seen.append({"question": question, **kw})
        return fake_result(question, **kw)

    monkeypatch.setattr(agent, "ask", ask)
    return seen


# --- R14, R16: rows -------------------------------------------------------------------------------

def test_rows_have_provider_model_and_tokens(calls):
    cases = CASES[:3]
    rows, stop = run_eval.run_agent_cases(cases, client="C", provider="openai_compat", model="m/x", workers=2)
    assert stop is None and [r["id"] for r in rows] == [c["id"] for c in cases]
    for r in rows:
        assert r["provider"] == "openai_compat" and r["model"] == "served-model"
        assert (r["input_tokens"], r["output_tokens"], r["tokens"]) == (100, 20, 120)
        assert "judge_model" not in r and "error" not in r
    assert all(c["client"] == "C" and c["model"] == "m/x" and c["provider"] == "openai_compat" for c in calls)


# --- R15: judge ----------------------------------------------------------------------------------

class FakeChat:
    def __init__(self, script):
        self.script, self.calls = list(script), []

    def chat(self, payload):
        self.calls.append(payload)
        return self.script.pop(0)


def chat_reply(content):
    return {"choices": [{"message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 50, "completion_tokens": 7}}


def test_openai_compat_judge_parses_json():
    fake = FakeChat([chat_reply('{"unsupported_claims": ["$5M"], "faithful": false}')])
    j = run_eval.judge(fake, "judge-m", "q?", [{"a": 1}], "ans", provider="openai_compat")
    assert j == {"faithful": False, "unsupported_claims": ["$5M"], "judge_input_tokens": 50,
                 "judge_output_tokens": 7}
    payload = fake.calls[0]
    assert payload["model"] == "judge-m" and payload["response_format"] == {"type": "json_object"}
    content = payload["messages"][0]["content"]
    assert content.startswith(run_eval.JUDGE_PROMPT.split("{")[0]) and content.endswith(run_eval.JUDGE_JSON_INSTRUCTION)


@pytest.mark.parametrize("bad", ["not json", '{"faithful": true}', "[1]", None, '{"faithful": "yes", '
                                                                                '"unsupported_claims": []}'])
def test_openai_compat_judge_invalid_json(bad):
    j = run_eval.judge(FakeChat([chat_reply(bad)]), "m", "q", [], "a", provider="openai_compat")
    assert j["faithful"] is None and j["unsupported_claims"] == ["judge returned invalid JSON"]
    assert j["judge_input_tokens"] == 50


def test_anthropic_judge_records_tokens():
    resp = NS(stop_reason="end_turn", content=[NS(type="text", text='{"unsupported_claims": [], "faithful": true}')],
              usage=NS(input_tokens=30, output_tokens=4))
    sent = []
    client = NS(messages=NS(create=lambda **kw: sent.append(kw) or resp))
    j = run_eval.judge(client, "claude-opus-5-5", "q", [], "a")
    assert j == {"unsupported_claims": [], "faithful": True, "judge_input_tokens": 30, "judge_output_tokens": 4}
    assert sent[0]["model"] == "claude-opus-5-5" and "format" in sent[0]["output_config"]


def test_rows_record_judge(calls):
    fake = FakeChat([chat_reply('{"unsupported_claims": [], "faithful": true}')])
    rows, _ = run_eval.run_agent_cases(CASES[:1], client="C", judge_client=fake, provider="anthropic",
                                       model="claude-opus-5-5", judge_provider="openai_compat", judge_model="jm")
    r = rows[0]
    assert r["judge_model"] == "jm" and r["judge_faithful"] is True
    assert (r["judge_input_tokens"], r["judge_output_tokens"]) == (50, 7)


# --- R19: early stop and error rows ---------------------------------------------------------------

def test_daily_limit_stops_run(monkeypatch):
    seen = []

    def ask(question, **kw):
        seen.append(question)
        if len(seen) == 3:
            raise DailyLimitError(429, "tokens per day (TPD)")
        return fake_result(question, **kw)

    monkeypatch.setattr(agent, "ask", ask)
    cases = CASES[:5]
    rows, stop = run_eval.run_agent_cases(cases, client=None, provider="openai_compat", model="m", workers=1)
    assert stop == "daily_limit" and len(seen) == 3
    assert [r["id"] for r in rows] == [c["id"] for c in cases[:2]]


def test_daily_limit_from_judge_stops_run(calls):
    class Boom:
        def chat(self, payload):
            raise DailyLimitError(429, "requests per day (RPD)")

    rows, stop = run_eval.run_agent_cases(CASES[:4], client=None, judge_client=Boom(), provider="openai_compat",
                                          model="m", judge_provider="openai_compat", judge_model="m", workers=1)
    assert stop == "daily_limit" and rows == [] and len(calls) == 1


def test_other_errors_become_rows_and_run_continues(monkeypatch):
    def ask(question, **kw):
        if question == CASES[1]["question"]:
            raise ValueError("boom")
        return fake_result(question, **kw)

    monkeypatch.setattr(agent, "ask", ask)
    rows, stop = run_eval.run_agent_cases(CASES[:4], client=None, provider="anthropic", model="claude-x",
                                          workers=3)
    assert stop is None and [r["id"] for r in rows] == [c["id"] for c in CASES[:4]]
    err = rows[1]
    assert err["error"] == "ValueError: boom" and err["answer_correct"] is False
    assert err["retrieval_hit"] is None and err["citation_ok"] is None and err["numeric_faithfulness"] is None
    assert err["provider"] == "anthropic" and err["model"] == "claude-x"
    assert all("error" not in r for i, r in enumerate(rows) if i != 1)
    text = run_eval.summarize(rows, "agent", {"provider": "anthropic", "model": "claude-x", "selected": 4})
    assert "Errors: 1" in text


# --- R18: summary, cost and naming ----------------------------------------------------------------

def test_estimate_cost():
    m = 1_000_000
    assert run_eval.estimate_cost("anthropic", "claude-haiku-5-5", m, m) == pytest.approx(0.60)
    assert run_eval.estimate_cost("anthropic", "claude-opus-5-5", m, m) == pytest.approx(24.0)
    assert run_eval.estimate_cost("openai_compat", "openai/gpt-oss-120b", m, m) == 0
    assert run_eval.estimate_cost("anthropic", "claude-sonnet-x", m, m) is None
    # judge tokens at the judge model's rate
    assert run_eval.estimate_cost("openai_compat", "oss", m, m, "anthropic", "claude-opus-5-5", m, 0) == 4.0
    assert run_eval.estimate_cost("anthropic", "claude-haiku-5-5", m, m, "anthropic", "claude-zzz", 1, 1) is None
    assert run_eval.format_cost(0.0, ["openai_compat"]) == "$0.00 (free tier assumed)"
    assert run_eval.format_cost(None, ["anthropic"]) == "n/a"
    assert run_eval.format_cost(24.0, ["anthropic"]) == "$24.00"


def test_summary_header():
    rows = [{"id": "a", "category": "search", "answer_correct": True, "tokens": 120, "input_tokens": 100,
             "output_tokens": 20, "judge_input_tokens": 5, "judge_output_tokens": 1, "seconds": 1.0}]
    meta = {"provider": "openai_compat", "model": "openai/gpt-oss-120b", "base_url": "https://g.test/v1",
            "reasoning_effort": "medium", "judge_provider": "openai_compat", "judge_model": "openai/gpt-oss-120b",
            "selected": 5, "stop_reason": "daily_limit"}
    text = run_eval.summarize(rows, "agent", meta)
    lines = text.splitlines()
    assert lines[0] == "Provider: openai_compat"
    for expected in ["Base URL: https://g.test/v1", "Reasoning effort: medium", "Model: openai/gpt-oss-120b",
                     "Judge: openai_compat / openai/gpt-oss-120b",
                     "Cases: 1 of 5 run (stopped: daily rate limit)", "Errors: 0",
                     "Tokens: input 100, output 20, judge 6", "Estimated cost: $0.00 (free tier assumed)"]:
        assert any(line.startswith(expected) for line in lines), expected
    assert text.index("Estimated cost") < text.index("| category |") < text.index("Mean latency")

    claude = run_eval.summarize(rows, "agent", {"provider": "anthropic", "model": "claude-opus-5-5", "selected": 1})
    assert "Base URL" not in claude and "Judge:" not in claude and "stopped" not in claude
    assert "Estimated cost: $0.00" in claude  # 100 in + 20 out on Opus rounds to $0.00
    assert run_eval.summarize([], "agent", meta)  # an empty run (limit hit on case 1) does not crash


def test_result_stem():
    assert (run_eval.result_stem("agent", "20261213-101010", "openai_compat", "openai/gpt-oss-120b")
            == "agent-openai_compat-openai_gpt-oss-120b-20261213-101010")
    assert run_eval.result_stem("agent", "S", "anthropic", "claude-opus-5-5") == "agent-anthropic-claude-opus-5-5-S"
    assert run_eval.result_stem("tools", "S") == "tools-S"


# --- R20, R21: selection and workers --------------------------------------------------------------

def test_select_cases():
    five = run_eval.select_cases(CASES, per_category=5)
    assert len(five) == 30 and len(CATEGORIES) == 6
    assert five == [c for c in CASES if c in five]  # file order kept
    for cat in CATEGORIES:
        assert [c for c in five if c["category"] == cat] == [c for c in CASES if c["category"] == cat][:5]
    assert run_eval.select_cases(CASES, category="search", per_category=2) == \
        [c for c in CASES if c["category"] == "search"][:2]
    assert run_eval.select_cases(CASES, per_category=5, limit=7) == five[:7]
    assert run_eval.select_cases(CASES, limit=3) == CASES[:3]
    assert run_eval.select_cases(CASES) == CASES


def test_default_workers():
    assert run_eval.default_workers("anthropic") == 4
    assert run_eval.default_workers("openai_compat") == 1
    assert run_eval.default_workers("openai_compat", 3) == 3


# --- R14: missing key fails fast ------------------------------------------------------------------

def test_agent_mode_without_key_fails_fast_and_writes_nothing():
    results = ROOT / "evals" / "results"
    before = set(results.iterdir()) if results.exists() else set()
    env = {k: v for k, v in os.environ.items() if not k.startswith("SB_OPENAI") and k not in
           ("SB_MODEL", "SB_JUDGE_PROVIDER", "SB_JUDGE_MODEL")}
    env["SB_PROVIDER"] = "openai_compat"
    p = subprocess.run([sys.executable, "evals/run_eval.py", "agent", "--per-category", "1"], cwd=ROOT, env=env,
                       capture_output=True, text=True, timeout=120)
    assert p.returncode != 0
    assert "SB_OPENAI_API_KEY is not set" in p.stderr and "Traceback" not in p.stderr
    after = set(results.iterdir()) if results.exists() else set()
    assert after == before


# --- verification follow-ups: keep answers on judge/scoring errors, stop on auth failures ----------

def test_judge_error_keeps_answer_metrics_and_tokens(calls):
    class Broken:
        def chat(self, payload):
            raise oc.OpenAICompatError(400, "judge request too large")

    case = next(c for c in CASES if c["category"] == "unanswerable")
    rows, stop = run_eval.run_agent_cases([case], client=None, judge_client=Broken(), provider="anthropic",
                                          model="claude-opus-5-5", judge_provider="openai_compat",
                                          judge_model="jm")
    r = rows[0]
    assert stop is None and "error" not in r
    assert r["answer"] == "I could not find that in the dataset." and r["answer_correct"] is True
    assert (r["input_tokens"], r["output_tokens"]) == (100, 20) and r["numeric_faithfulness"] == 1.0
    assert r["judge_faithful"] is None and r["judge_error"] == "OpenAICompatError: HTTP 400: judge request too large"
    assert r["judge_model"] == "jm" and r["judge_input_tokens"] == 0
    text = run_eval.summarize(rows, "agent", {"provider": "anthropic", "model": "claude-opus-5-5", "selected": 1,
                                              "judge_provider": "openai_compat", "judge_model": "jm"})
    assert "Errors: 0" in text and "Judge errors: 1, scoring errors: 0" in text


def test_scoring_error_keeps_answer(calls, monkeypatch):
    def boom(*a):
        raise KeyError("gold")

    monkeypatch.setattr(run_eval, "score_answer", boom)
    rows, _ = run_eval.run_agent_cases(CASES[:1], client=None, provider="anthropic", model="claude-opus-5-5")
    r = rows[0]
    assert "error" not in r and r["scoring_error"] == "KeyError: 'gold'"
    assert r["answer"] and r["input_tokens"] == 100 and r["answer_correct"] is False and r["retrieval_hit"] is None


def anthropic_status_error(status):
    import anthropic
    import httpx

    cls = {401: anthropic.AuthenticationError, 403: anthropic.PermissionDeniedError}[status]
    resp = httpx.Response(status, request=httpx.Request("POST", "https://api.anthropic.test/v1/messages"))
    return cls("auth problem", response=resp, body=None)


@pytest.mark.parametrize("make_exc", [lambda: oc.OpenAICompatError(401, "Invalid API Key"),
                                      lambda: oc.OpenAICompatError(403, "forbidden"),
                                      lambda: anthropic_status_error(401),
                                      lambda: anthropic_status_error(403)])
def test_auth_failure_stops_run(monkeypatch, make_exc):
    seen = []

    def ask(question, **kw):
        seen.append(question)
        if len(seen) == 2:
            raise make_exc()
        return fake_result(question, **kw)

    monkeypatch.setattr(agent, "ask", ask)
    rows, stop = run_eval.run_agent_cases(CASES[:5], client=None, provider="anthropic", model="m", workers=1)
    assert stop == "auth_failed" and len(rows) == 1 and len(seen) == 2
    assert "error" not in rows[0]


def test_auth_failure_from_judge_stops_run(calls):
    class Denied:
        def chat(self, payload):
            raise oc.OpenAICompatError(401, "Invalid API Key")

    rows, stop = run_eval.run_agent_cases(CASES[:3], client=None, judge_client=Denied(), provider="anthropic",
                                          model="m", judge_provider="openai_compat", judge_model="jm", workers=1)
    assert stop == "auth_failed" and rows == [] and len(calls) == 1


def test_other_status_errors_do_not_stop():
    assert run_eval.stop_reason_for(oc.OpenAICompatError(413, "too big")) is None
    assert run_eval.stop_reason_for(oc.RateLimitError(429, "busy")) is None
    assert run_eval.stop_reason_for(ValueError("x")) is None
    assert run_eval.stop_reason_for(oc.DailyLimitError(429, "per day")) == "daily_limit"


def test_main_auth_failure_writes_partial_results_and_exits(monkeypatch, tmp_path, capsys):
    from shadow_budget import config

    def ask(question, **kw):
        raise oc.OpenAICompatError(401, "Invalid API Key")

    cases_file = tmp_path / "cases.jsonl"
    cases_file.write_text("".join(json.dumps(c) + "\n" for c in CASES[:2]))
    monkeypatch.setattr(run_eval, "HERE", tmp_path)
    monkeypatch.setattr(agent, "make_client", lambda provider: object())
    monkeypatch.setattr(agent, "ask", ask)
    monkeypatch.setattr(config, "AGENT_PROVIDER", "openai_compat")
    monkeypatch.setattr(config, "AGENT_MODEL", "openai/gpt-oss-120b")
    monkeypatch.setattr(sys, "argv", ["run_eval.py", "agent", "--cases", str(cases_file)])
    with pytest.raises(SystemExit) as e:
        run_eval.main()
    assert "Authentication failed" in str(e.value.code)
    out = capsys.readouterr().out
    assert "Stopped early: authentication failed after 0 of 2 cases" in out
    assert "Cases: 0 of 2 run (stopped: authentication failed)" in out
    assert len(list((tmp_path / "results").glob("agent-openai_compat-openai_gpt-oss-120b-*.jsonl"))) == 1


def test_default_workers_follow_judge_provider():
    assert run_eval.default_workers("anthropic", judge_provider="openai_compat") == 1
    assert run_eval.default_workers("anthropic", judge_provider="anthropic") == 4
    assert run_eval.default_workers("anthropic", 2, judge_provider="openai_compat") == 2
