"""The agent loop against a fake Claude: no network, no API key."""
import json
from types import SimpleNamespace as NS

from shadow_budget import agent


class FakeMessages:
    def __init__(self, script):
        self.script, self.calls = list(script), []

    def create(self, **kw):
        self.calls.append(kw)
        return self.script.pop(0)


def msg(content, stop):
    return NS(content=content, stop_reason=stop, model="fake-model",
              usage=NS(input_tokens=10, output_tokens=5))


def test_loop_runs_tools_and_returns_trace():
    ref = "SB-2019-000001"
    fake = FakeMessages([
        msg([NS(type="tool_use", id="t1", name="get_contract", input={"reference_number": ref})], "tool_use"),
        msg([NS(type="text", text=f"It was flagged. [ref: {ref}]")], "end_turn"),
    ])
    r = agent.ask("why flagged?", client=NS(beta=NS(messages=fake)))
    assert r.answer.endswith(f"[ref: {ref}]")
    assert [c.name for c in r.tool_calls] == ["get_contract"]
    assert r.tool_calls[0].output["found"] is True
    # tool result went back to the model as JSON
    sent = fake.calls[1]["messages"][2]["content"][0]  # [user, assistant, tool results, ...]
    assert sent["type"] == "tool_result" and json.loads(sent["content"])["found"] is True
    assert fake.calls[0]["tools"] == agent.TOOL_SCHEMAS


def test_bad_tool_arguments_are_reported_not_raised():
    fake = FakeMessages([
        msg([NS(type="tool_use", id="t1", name="get_contract", input={"wrong": 1})], "tool_use"),
        msg([NS(type="text", text="done")], "end_turn"),
    ])
    r = agent.ask("x", client=NS(beta=NS(messages=fake)))
    assert r.tool_calls[0].is_error and r.answer == "done"


def test_refusal_and_step_limit():
    fake = FakeMessages([msg([], "refusal")])
    assert "can't help" in agent.ask("x", client=NS(beta=NS(messages=fake))).answer
    loop = [msg([NS(type="tool_use", id=f"t{i}", name="dataset_overview", input={})], "tool_use")
            for i in range(3)]
    r = agent.ask("x", client=NS(beta=NS(messages=FakeMessages(loop))), max_steps=3)
    assert r.stop_reason == "max_steps"


def test_tool_schemas_are_valid():
    names = {t["name"] for t in agent.TOOL_SCHEMAS}
    assert names == {"dataset_overview", "search_contracts", "get_contract", "vendor_profile",
                     "department_spend", "list_anomalies"}
    for t in agent.TOOL_SCHEMAS:
        assert t["description"] and t["input_schema"]["type"] == "object"


def test_fallbacks_only_sent_to_models_that_support_them():
    for model, expected in [("claude-opus-5-5", True), ("claude-haiku-5-5", False)]:
        fake = FakeMessages([msg([NS(type="text", text="ok")], "end_turn")])
        agent.ask("x", client=NS(beta=NS(messages=fake)), model=model)
        assert ("fallbacks" in fake.calls[0]) is expected
        assert ("betas" in fake.calls[0]) is expected
