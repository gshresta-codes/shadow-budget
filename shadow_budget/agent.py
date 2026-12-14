"""Claude agent that answers procurement questions with the Shadow Budget tools.

    python -m shadow_budget.agent "Which vendors did Health Canada pay most in 2022?"

A manual tool-use loop (not the SDK's beta tool runner) so every tool call
and its output is recorded in a trace. The API returns the trace with the
answer, and the eval uses it to check faithfulness.
"""
from __future__ import annotations

import json
import sys
import time
from dataclasses import asdict, dataclass, field

import anthropic
from anthropic import beta_tool

from shadow_budget import tools
from shadow_budget.config import AGENT_EFFORT, AGENT_MODEL, MAX_AGENT_STEPS

SYSTEM_PROMPT = """You answer questions about Canadian federal government contracts \
using the Shadow Budget tools, which read a database built from open.canada.ca \
proactive-disclosure contract data, with statistical anomaly flags.

How to answer:
- Get every number, name and date from a tool result in this conversation. If the \
tools did not return it, say you could not find it; do not estimate or use outside knowledge.
- Cite the contract reference numbers your answer relies on, in the form [ref: XXX].
- If a tool matched a different vendor or department name than the user typed, say which one you used.
- Anomaly flags are statistical signals, not proof of wrongdoing. Say so when you discuss them.
- Give dollar amounts in Canadian dollars, rounded sensibly (e.g. $1.24M).
- Keep answers short: a direct answer first, then the supporting detail."""

_FUNCS = {fn.__name__: fn for fn in tools.TOOLS}
TOOL_SCHEMAS = [beta_tool(fn).to_dict() for fn in tools.TOOLS]


@dataclass
class ToolCall:
    name: str
    input: dict
    output: dict
    is_error: bool = False


@dataclass
class AgentResult:
    question: str
    answer: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    model: str = ""
    stop_reason: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    seconds: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


def run_tool(name: str, args: dict) -> tuple[dict, bool]:
    fn = _FUNCS.get(name)
    if fn is None:
        return {"error": f"Unknown tool {name}"}, True
    try:
        return fn(**args), False
    except TypeError as e:  # bad arguments: tell the model so it can retry
        return {"error": f"Bad arguments for {name}: {e}"}, True
    except Exception as e:  # noqa: BLE001 - report any tool failure to the model
        return {"error": f"{type(e).__name__}: {e}"}, True


# Models that accept server-side refusal fallbacks. Others (e.g. Claude Haiku 5.5)
# reject the parameter, so it is only sent to these.
FALLBACK_MODELS = ("claude-fable-5-2", "claude-fable-5-1", "claude-mythos-5-2", "claude-mythos-5-1",
                   "claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5")


def fallback_kwargs(model: str) -> dict:
    """On a safety decline, re-run on a fallback model instead of failing (where supported)."""
    if model in FALLBACK_MODELS:
        return {"betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"}
    return {}


def ask(question: str, client: anthropic.Anthropic | None = None,
        model: str = AGENT_MODEL, effort: str = AGENT_EFFORT,
        max_steps: int = MAX_AGENT_STEPS) -> AgentResult:
    client = client or anthropic.Anthropic()
    t0 = time.time()
    result = AgentResult(question=question, answer="", model=model)
    messages: list[dict] = [{"role": "user", "content": question}]

    for _ in range(max_steps):
        resp = client.beta.messages.create(
            model=model,
            max_tokens=16000,
            system=SYSTEM_PROMPT,
            tools=TOOL_SCHEMAS,
            messages=messages,
            output_config={"effort": effort},
            **fallback_kwargs(model),
        )
        result.input_tokens += resp.usage.input_tokens
        result.output_tokens += resp.usage.output_tokens
        result.stop_reason = resp.stop_reason or ""
        result.model = resp.model

        if resp.stop_reason == "refusal":
            result.answer = "Sorry, I can't help with that question."
            break
        if resp.stop_reason == "max_tokens":
            result.answer = "".join(b.text for b in resp.content if b.type == "text") + " [truncated]"
            break

        messages.append({"role": "assistant", "content": resp.content})
        uses = [b for b in resp.content if b.type == "tool_use"]
        if resp.stop_reason != "tool_use" or not uses:
            result.answer = "".join(b.text for b in resp.content if b.type == "text").strip()
            break

        tool_results = []
        for b in uses:
            out, err = run_tool(b.name, dict(b.input))
            result.tool_calls.append(ToolCall(b.name, dict(b.input), out, err))
            tool_results.append({"type": "tool_result", "tool_use_id": b.id,
                                 "content": json.dumps(out, default=str), "is_error": err})
        messages.append({"role": "user", "content": tool_results})
    else:
        result.answer = "I ran out of steps before finishing. Try a narrower question."
        result.stop_reason = "max_steps"

    result.seconds = round(time.time() - t0, 2)
    return result


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or "Give me an overview of the dataset."
    r = ask(q)
    for c in r.tool_calls:
        print(f"  -> {c.name}({json.dumps(c.input)})")
    print("\n" + r.answer)
