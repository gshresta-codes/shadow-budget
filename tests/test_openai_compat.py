"""OpenAI-compatible provider: config, httpx client (MockTransport) and agent loop (FakeChat). No network."""
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import httpx
import pytest

from shadow_budget import agent, config
from shadow_budget.config import ConfigError
from shadow_budget.openai_compat import (
    DailyLimitError,
    OpenAICompatClient,
    OpenAICompatError,
    RateLimitError,
    parse_try_again,
)

KEY = "sk-test-secret-key-123"
REF = "SB-2019-000001"
ROOT = Path(__file__).resolve().parent.parent
PROVIDER_VARS = ["SB_PROVIDER", "SB_MODEL", "SB_OPENAI_BASE_URL", "SB_OPENAI_API_KEY", "SB_OPENAI_MAX_TOKENS",
                 "SB_OPENAI_REASONING_EFFORT", "SB_JUDGE_PROVIDER", "SB_JUDGE_MODEL"]


# --- config (R1) -------------------------------------------------------------------------------

def load_config(monkeypatch, **env):
    """A fresh copy of shadow_budget/config.py read under `env` (the shared module is left alone)."""
    for var in PROVIDER_VARS:
        monkeypatch.delenv(var, raising=False)
    for var, value in env.items():
        monkeypatch.setenv(var, value)
    spec = importlib.util.spec_from_file_location("_config_under_test", config.__file__)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_config_defaults_are_anthropic(monkeypatch):
    c = load_config(monkeypatch)
    assert c.AGENT_PROVIDER == "anthropic" and c.AGENT_MODEL == "claude-opus-5-5"
    assert c.JUDGE_PROVIDER == "anthropic" and c.JUDGE_MODEL == "claude-opus-5-5"
    assert c.OPENAI_BASE_URL == "https://api.groq.com/openai/v1"
    assert c.OPENAI_API_KEY == "" and c.OPENAI_MAX_TOKENS == 4096 and c.OPENAI_REASONING_EFFORT is None


def test_config_openai_compat_defaults(monkeypatch):
    c = load_config(monkeypatch, SB_PROVIDER="openai_compat")
    assert c.AGENT_MODEL == "openai/gpt-oss-120b"
    assert c.JUDGE_PROVIDER == "openai_compat" and c.JUDGE_MODEL == "openai/gpt-oss-120b"
    c = load_config(monkeypatch, SB_PROVIDER="openai_compat", SB_MODEL="m1", SB_JUDGE_PROVIDER="anthropic")
    assert c.AGENT_MODEL == "m1" and c.JUDGE_MODEL == "claude-opus-5-5"
    c = load_config(monkeypatch, SB_JUDGE_PROVIDER="openai_compat")  # Claude agent, free judge
    assert c.AGENT_PROVIDER == "anthropic" and c.AGENT_MODEL == "claude-opus-5-5"
    assert c.JUDGE_PROVIDER == "openai_compat" and c.JUDGE_MODEL == "openai/gpt-oss-120b"
    c = load_config(monkeypatch, SB_PROVIDER="openai_compat", SB_MODEL="m1", SB_JUDGE_MODEL="j1",
                    SB_OPENAI_MAX_TOKENS="1000", SB_OPENAI_REASONING_EFFORT="medium")
    assert c.JUDGE_MODEL == "j1" and c.OPENAI_MAX_TOKENS == 1000 and c.OPENAI_REASONING_EFFORT == "medium"


def test_unknown_provider_raises_when_client_is_created():
    with pytest.raises(ValueError, match="anthropic, openai_compat"):
        agent.make_client("bogus")
    with pytest.raises(ValueError, match="anthropic, openai_compat"):
        agent.ask("x", client=object(), provider="bogus")


def test_make_client_needs_key(monkeypatch):
    monkeypatch.setattr(config, "OPENAI_API_KEY", "")
    with pytest.raises(ValueError, match="SB_OPENAI_API_KEY is not set"):
        agent.make_client("openai_compat")
    monkeypatch.setattr(config, "OPENAI_API_KEY", KEY)
    client = agent.make_client("openai_compat")
    assert isinstance(client, OpenAICompatClient) and KEY not in repr(client)


def test_cli_without_key_exits_cleanly():
    env = {k: v for k, v in os.environ.items() if k not in PROVIDER_VARS}
    env["SB_PROVIDER"] = "openai_compat"
    p = subprocess.run([sys.executable, "-m", "shadow_budget.agent", "x"], cwd=ROOT, env=env,
                       capture_output=True, text=True, timeout=120)
    assert p.returncode != 0
    assert "SB_OPENAI_API_KEY is not set" in p.stderr and "Traceback" not in p.stderr


# --- client (R3-R6) ---------------------------------------------------------------------------

def make_client(responses, base_url="https://api.example.test/openai/v1"):
    """A client whose transport replays `responses` (httpx.Response or callables) and records requests."""
    queue, requests, waits = list(responses), [], []

    def handler(request):
        requests.append(request)
        r = queue.pop(0)
        return r(request) if callable(r) else r

    client = OpenAICompatClient(base_url, KEY, transport=httpx.MockTransport(handler), sleep=waits.append)
    return client, requests, waits


OK = {"choices": [{"message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}]}


def err(status, message, headers=None):
    return httpx.Response(status, json={"error": {"message": message}}, headers=headers)


def test_200_returns_dict_and_sends_auth():
    client, reqs, waits = make_client([httpx.Response(200, json=OK)], base_url="https://x.test/v1beta/openai/")
    assert client.chat({"model": "m"}) == OK
    assert str(reqs[0].url) == "https://x.test/v1beta/openai/chat/completions"  # no doubled slash
    assert reqs[0].headers["authorization"] == f"Bearer {KEY}"
    assert json.loads(reqs[0].content) == {"model": "m"} and waits == []


def test_400_raises_with_status_and_no_key():
    client, _, waits = make_client([err(400, f"tool_use_failed: bad call for key {KEY}")])
    with pytest.raises(OpenAICompatError) as e:
        client.chat({})
    assert e.value.status == 400 and "tool_use_failed" in str(e.value)
    assert KEY not in str(e.value) and KEY not in e.value.message and waits == []


def test_401_and_413_are_not_retried():
    for status in (401, 413):
        client, reqs, _ = make_client([err(status, "nope")])
        with pytest.raises(OpenAICompatError) as e:
            client.chat({})
        assert e.value.status == status and len(reqs) == 1
        assert not isinstance(e.value, RateLimitError)


def test_500_then_200_retries_once():
    client, reqs, waits = make_client([err(500, "oops"), httpx.Response(200, json=OK)])
    assert client.chat({}) == OK
    assert len(reqs) == 2 and waits == [2]


def test_server_errors_give_up_after_two_retries():
    client, reqs, waits = make_client([err(503, "down")] * 3)
    with pytest.raises(OpenAICompatError) as e:
        client.chat({})
    assert e.value.status == 503 and len(reqs) == 3 and waits == [2, 4]


def test_key_with_trailing_newline_is_stripped_and_never_leaks():
    def boom(request):
        raise httpx.ConnectError(f"cannot connect, headers were {dict(request.headers)}", request=request)

    def echo(request):  # the server quotes the auth header back
        return err(400, f"bad header {request.headers['authorization']}")

    responses = [httpx.Response(200, json=OK), echo, boom]
    reqs = []

    def handler(request):
        reqs.append(request)
        r = responses.pop(0)
        return r(request) if callable(r) else r

    client = OpenAICompatClient("https://x.test/v1", KEY + "\n", transport=httpx.MockTransport(handler),
                                sleep=lambda s: None)
    assert client.chat({}) == OK
    assert reqs[0].headers["authorization"] == f"Bearer {KEY}"
    for _ in range(2):
        with pytest.raises(OpenAICompatError) as e:
            client.chat({})
        text = f"{e.value} {e.value.message!r} {e.value!r} {e.value.__cause__} {e.value.__context__}"
        assert KEY not in text


@pytest.mark.parametrize("bad", [KEY[:5] + "\x00" + KEY[5:], KEY[:5] + "\r\n" + KEY[5:], KEY + "é", "\n"])
def test_key_with_control_or_non_ascii_chars_is_rejected(bad):
    with pytest.raises(ConfigError) as e:
        OpenAICompatClient("https://x.test/v1", bad)
    assert KEY not in str(e.value) and KEY[:5] not in str(e.value)


def test_transport_errors_never_include_exception_text():
    for exc in (httpx.LocalProtocolError(f"Illegal header value b'Bearer {KEY}'"),
                UnicodeEncodeError("ascii", f"Bearer {KEY}", 0, 1, "bad"),
                httpx.ReadTimeout(f"timeout {KEY}")):
        def raiser(request, exc=exc):
            raise exc

        client, _, _ = make_client([raiser])
        with pytest.raises(OpenAICompatError) as e:
            client.chat({})
        assert e.value.status == 0 and type(exc).__name__ in str(e.value)
        assert KEY not in f"{e.value} {e.value.__cause__} {e.value.__context__}"


def test_connection_error_has_status_0_and_no_key():
    def boom(request):
        raise httpx.ConnectError(f"cannot connect with {KEY}", request=request)

    client, _, _ = make_client([boom])
    with pytest.raises(OpenAICompatError) as e:
        client.chat({})
    assert e.value.status == 0 and KEY not in str(e.value)


def test_429_honours_retry_after():
    client, _, waits = make_client([err(429, "slow down", {"Retry-After": "3"}), httpx.Response(200, json=OK)])
    assert client.chat({}) == OK and waits == [3]


def test_429_uses_try_again_hint():
    msg = "Rate limit reached for model in tokens per minute (TPM): Please try again in 7.5s."
    client, _, waits = make_client([err(429, msg), httpx.Response(200, json=OK)])
    assert client.chat({}) == OK and waits == [7.5]
    assert parse_try_again("try again in 1m2.5s") == 62.5
    assert parse_try_again("try again in 450ms") == pytest.approx(0.45)


def test_429_daily_limit_stops_without_waiting():
    msg = "Rate limit reached for model on requests per day (RPD): Limit 1000. Please try again in 1m26s."
    client, reqs, waits = make_client([err(429, msg)])
    with pytest.raises(DailyLimitError) as e:
        client.chat({})
    assert waits == [] and len(reqs) == 1 and e.value.status == 429
    assert isinstance(e.value, OpenAICompatError)


def test_429_long_wait_counts_as_daily_limit():
    client, _, waits = make_client([err(429, "busy", {"Retry-After": "600"})])
    with pytest.raises(DailyLimitError):
        client.chat({})
    assert waits == []


def test_429_backoff_then_rate_limit_error():
    client, reqs, waits = make_client([err(429, "busy")] * 7)
    with pytest.raises(RateLimitError) as e:
        client.chat({})
    assert len(reqs) == 7 and waits == [2, 4, 8, 16, 32, 60]
    assert isinstance(e.value, OpenAICompatError) and KEY not in str(e.value)


# --- tool schemas (R8) ------------------------------------------------------------------------

def _contains_null_type(node):
    if isinstance(node, dict):
        return node.get("type") == "null" or any(_contains_null_type(v) for v in node.values())
    if isinstance(node, list):
        return any(_contains_null_type(v) for v in node)
    return False


def test_openai_tool_schemas_derived_from_tool_schemas():
    assert len(agent.OPENAI_TOOL_SCHEMAS) == 6
    by_name = {t["name"]: t for t in agent.TOOL_SCHEMAS}
    assert [t["function"]["name"] for t in agent.OPENAI_TOOL_SCHEMAS] == [t["name"] for t in agent.TOOL_SCHEMAS]
    for t in agent.OPENAI_TOOL_SCHEMAS:
        assert t["type"] == "function"
        fn = t["function"]
        assert fn["description"] == by_name[fn["name"]]["description"]
        assert fn["parameters"]["type"] == "object"
        assert fn["parameters"].get("required", []) == by_name[fn["name"]]["input_schema"].get("required", [])
        assert not _contains_null_type(fn["parameters"]) and "anyOf" not in json.dumps(fn["parameters"])
    search = next(t for t in agent.OPENAI_TOOL_SCHEMAS if t["function"]["name"] == "search_contracts")
    assert search["function"]["parameters"]["properties"]["year_from"]["type"] == "integer"


# --- agent loop (R7, R9-R12) ------------------------------------------------------------------

class FakeChat:
    def __init__(self, script):
        self.script, self.calls = list(script), []

    def chat(self, payload):
        self.calls.append(json.loads(json.dumps(payload)))  # snapshot: the loop mutates messages
        return self.script.pop(0)


def completion(content=None, tool_calls=None, finish="stop", usage=True, model="fake-oss", **extra):
    message = {"role": "assistant", "content": content, **extra}
    if tool_calls is not None:
        message["tool_calls"] = tool_calls
    resp = {"choices": [{"index": 0, "message": message, "finish_reason": finish}]}
    if model:
        resp["model"] = model
    if usage:
        resp["usage"] = {"prompt_tokens": 10, "completion_tokens": 5}
    return resp


def call(name, args, id_="c1"):
    return {"id": id_, "type": "function",
            "function": {"name": name, "arguments": args if isinstance(args, str) else json.dumps(args)}}


def ask(fake, **kw):
    return agent.ask("why flagged?", client=fake, model="req-model", provider="openai_compat", **kw)


def test_loop_runs_tools_and_returns_trace():
    fake = FakeChat([
        completion(tool_calls=[call("get_contract", {"reference_number": REF})], finish="tool_calls",
                   reasoning="thinking..."),
        completion(f"It was flagged. [ref: {REF}]  "),
    ])
    r = ask(fake)
    assert r.answer == f"It was flagged. [ref: {REF}]"
    assert [c.name for c in r.tool_calls] == ["get_contract"]
    assert r.tool_calls[0].input == {"reference_number": REF} and r.tool_calls[0].output["found"] is True
    assert not r.tool_calls[0].is_error
    assert r.stop_reason == "end_turn" and r.provider == "openai_compat" and r.model == "fake-oss"
    assert (r.input_tokens, r.output_tokens) == (20, 10)

    first = fake.calls[0]
    assert first["messages"][0] == {"role": "system", "content": agent.SYSTEM_PROMPT}
    assert first["messages"][1] == {"role": "user", "content": "why flagged?"}
    assert first["tools"] == agent.OPENAI_TOOL_SCHEMAS and first["tool_choice"] == "auto"
    assert first["model"] == "req-model" and first["max_tokens"] == config.OPENAI_MAX_TOKENS
    assert "temperature" not in first

    sent = fake.calls[1]["messages"]  # [system, user, assistant, tool]
    assert set(sent[2]) == {"role", "content", "tool_calls"} and "reasoning" not in sent[2]
    assert sent[2]["tool_calls"][0]["id"] == "c1"
    assert sent[3]["role"] == "tool" and sent[3]["tool_call_id"] == "c1"
    assert json.loads(sent[3]["content"])["found"] is True


def test_reasoning_effort_only_sent_when_configured(monkeypatch):
    monkeypatch.setattr(config, "OPENAI_REASONING_EFFORT", None)
    fake = FakeChat([completion("ok")])
    ask(fake)
    assert "reasoning_effort" not in fake.calls[0]
    monkeypatch.setattr(config, "OPENAI_REASONING_EFFORT", "medium")
    monkeypatch.setattr(config, "OPENAI_MAX_TOKENS", 1234)
    fake = FakeChat([completion("ok")])
    ask(fake)
    assert fake.calls[0]["reasoning_effort"] == "medium" and fake.calls[0]["max_tokens"] == 1234


def test_tool_calls_win_over_stop_finish_reason():
    fake = FakeChat([completion(tool_calls=[call("dataset_overview", {})], finish="stop"), completion("done")])
    r = ask(fake)
    assert [c.name for c in r.tool_calls] == ["dataset_overview"] and r.answer == "done"


def test_invalid_json_arguments_are_reported_and_loop_continues():
    fake = FakeChat([
        completion(tool_calls=[call("get_contract", '{"reference_number": ')], finish="tool_calls"),
        completion(tool_calls=[call("get_contract", '["a"]', id_="c2")], finish="tool_calls"),
        completion("done"),
    ])
    r = ask(fake)
    assert r.answer == "done" and len(r.tool_calls) == 2
    for tc, raw in zip(r.tool_calls, ['{"reference_number": ', '["a"]'], strict=True):
        assert tc.is_error and tc.input == {"_raw_arguments": raw}
        assert tc.output["error"].startswith("Arguments were not valid JSON: ")
    tool_msg = fake.calls[1]["messages"][3]
    assert tool_msg["role"] == "tool" and "not valid JSON" in json.loads(tool_msg["content"])["error"]


def test_bad_tool_arguments_are_reported_not_raised():
    fake = FakeChat([completion(tool_calls=[call("get_contract", {"wrong": 1})], finish="tool_calls"),
                     completion("done")])
    r = ask(fake)
    assert r.tool_calls[0].is_error and r.answer == "done"


def test_length_truncates():
    r = ask(FakeChat([completion("partial answer", finish="length")]))
    assert r.answer == "partial answer [truncated]" and r.stop_reason == "max_tokens"


def test_content_filter_matches_claude_refusal():
    r = ask(FakeChat([completion(None, finish="content_filter")]))
    assert r.answer == "Sorry, I can't help with that question." and r.stop_reason == "refusal"


def test_missing_usage_and_model_and_null_content():
    r = ask(FakeChat([completion(None, usage=False, model=None)]))
    assert (r.input_tokens, r.output_tokens) == (0, 0)
    assert r.model == "req-model" and r.answer == "" and r.stop_reason == "end_turn"
    resp = completion("ok")
    resp["usage"] = {"prompt_tokens": None}
    assert ask(FakeChat([resp])).input_tokens == 0


def test_missing_tool_call_id_is_filled_in():
    calls = [call("dataset_overview", {}), call("dataset_overview", {})]
    calls[0].pop("id")
    calls[1]["id"] = ""
    fake = FakeChat([completion(tool_calls=calls, finish="tool_calls"), completion("done")])
    ask(fake)
    sent = fake.calls[1]["messages"]
    assert [c["id"] for c in sent[2]["tool_calls"]] == ["call_0_0", "call_0_1"]
    assert [m["tool_call_id"] for m in sent[3:5]] == ["call_0_0", "call_0_1"]


def test_step_limit():
    loop = [completion(tool_calls=[call("dataset_overview", {}, id_=f"c{i}")], finish="tool_calls")
            for i in range(3)]
    r = ask(FakeChat(loop), max_steps=3)
    assert r.stop_reason == "max_steps"
    assert r.answer == "I ran out of steps before finishing. Try a narrower question."
    assert len(r.tool_calls) == 3


def test_agent_result_has_provider():
    d = agent.AgentResult(question="q", answer="a").to_dict()
    assert d["provider"] == "anthropic"


def test_programming_errors_are_not_swallowed():
    def bug(request):
        raise TypeError("a real bug")

    client, _, _ = make_client([bug])
    with pytest.raises(TypeError, match="a real bug"):
        client.chat({})
