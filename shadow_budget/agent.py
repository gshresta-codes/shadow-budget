"""Claude agent that answers procurement questions with the Shadow Budget tools.

    python -m shadow_budget.agent "Which vendors did Health Canada pay most in 2022?"

A manual tool-use loop (not the SDK's beta tool runner) so every tool call
and its output is recorded in a trace. The API returns the trace with the
answer, and the eval uses it to check faithfulness.

SB_PROVIDER=openai_compat runs the same prompt, tools and step limit against an
OpenAI-compatible chat-completions API (see shadow_budget/openai_compat.py) and
returns the same trace shape.
"""
from __future__ import annotations

import json
import sys
import time
from dataclasses import asdict, dataclass, field

import anthropic
from anthropic import beta_tool

from shadow_budget import config, tools
from shadow_budget.config import AGENT_EFFORT, AGENT_MODEL, AGENT_PROVIDER, MAX_AGENT_STEPS, ConfigError
from shadow_budget.openai_compat import OpenAICompatClient, OpenAICompatError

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


def _collapse_nullable(schema):
    """Turn `anyOf: [X, {"type": "null"}]` into X, recursively.

    Optional parameters are already left out of `required`, so the meaning is kept,
    and providers with a restricted schema subset (e.g. Gemini) accept the result.
    """
    if isinstance(schema, list):
        return [_collapse_nullable(s) for s in schema]
    if not isinstance(schema, dict):
        return schema
    out = {k: _collapse_nullable(v) for k, v in schema.items()}
    variants = out.get("anyOf")
    if isinstance(variants, list):
        non_null = [v for v in variants if v != {"type": "null"}]
        if len(non_null) == 1 and len(non_null) < len(variants):
            del out["anyOf"]
            out = {**non_null[0], **out}
            if out.get("default", ...) is None:  # a null default no longer fits the type
                del out["default"]
    return out


def to_openai_tools(schemas: list[dict]) -> list[dict]:
    """Anthropic tool schemas -> OpenAI chat-completions `tools` entries."""
    return [{"type": "function",
             "function": {"name": t["name"], "description": t["description"],
                          "parameters": _collapse_nullable(t["input_schema"])}}
            for t in schemas]


OPENAI_TOOL_SCHEMAS = to_openai_tools(TOOL_SCHEMAS)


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
    provider: str = "anthropic"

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


def make_client(provider: str = AGENT_PROVIDER):
    """The API client for `provider`. Raises ConfigError before any request if it cannot be built."""
    config.check_provider(provider)
    if provider == "anthropic":
        return anthropic.Anthropic()
    if not config.OPENAI_API_KEY.strip():
        raise ConfigError("SB_OPENAI_API_KEY is not set. Export it to use SB_PROVIDER=openai_compat "
                          f"(base URL {config.OPENAI_BASE_URL}).")
    return OpenAICompatClient(config.OPENAI_BASE_URL, config.OPENAI_API_KEY)


def ask(question: str, client=None,
        model: str = AGENT_MODEL, effort: str = AGENT_EFFORT,
        max_steps: int = MAX_AGENT_STEPS, provider: str = AGENT_PROVIDER) -> AgentResult:
    config.check_provider(provider)
    client = client or make_client(provider)
    if provider == "openai_compat":
        return _ask_openai_compat(question, client, model, max_steps)
    return _ask_anthropic(question, client, model, effort, max_steps)


def _ask_anthropic(question: str, client: anthropic.Anthropic, model: str, effort: str,
                   max_steps: int) -> AgentResult:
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


# OpenAI finish_reason -> the Claude stop_reason vocabulary, so runs compare directly.
STOP_REASONS = {"stop": "end_turn", "tool_calls": "tool_use", "length": "max_tokens",
                "content_filter": "refusal"}


def _parse_arguments(raw) -> tuple[dict | None, str]:
    """Tool-call arguments as a dict, or (None, error message) when they are not a JSON object."""
    if isinstance(raw, dict):
        return raw, ""
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return {}, ""  # no arguments at all, e.g. for dataset_overview
    try:
        args = json.loads(raw)
    except (TypeError, ValueError) as e:
        return None, f"Arguments were not valid JSON: {e}"
    if not isinstance(args, dict):
        return None, f"Arguments were not valid JSON: expected an object, got {type(args).__name__}"
    return args, ""


def _ask_openai_compat(question: str, client, model: str, max_steps: int) -> AgentResult:
    t0 = time.time()
    result = AgentResult(question=question, answer="", model=model, provider="openai_compat")
    messages: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT},
                            {"role": "user", "content": question}]

    for step in range(max_steps):
        payload = {"model": model, "messages": messages, "tools": OPENAI_TOOL_SCHEMAS,
                   "tool_choice": "auto", "max_tokens": config.OPENAI_MAX_TOKENS}
        if config.OPENAI_REASONING_EFFORT:
            payload["reasoning_effort"] = config.OPENAI_REASONING_EFFORT
        resp = client.chat(payload)

        usage = resp.get("usage") or {}
        result.input_tokens += int(usage.get("prompt_tokens") or 0)
        result.output_tokens += int(usage.get("completion_tokens") or 0)
        result.model = resp.get("model") or model
        choice = (resp.get("choices") or [{}])[0] or {}
        message = choice.get("message") or {}
        finish = choice.get("finish_reason") or ""
        content = message.get("content") or ""
        calls = message.get("tool_calls") or []
        result.stop_reason = STOP_REASONS.get(finish, finish)

        if calls:  # some providers say finish_reason="stop" alongside tool calls
            result.stop_reason = "tool_use"
            sent_calls, tool_messages = [], []
            for i, call in enumerate(calls):
                fn = call.get("function") or {}
                name = fn.get("name") or ""
                raw = fn.get("arguments")
                call_id = call.get("id") or f"call_{step}_{i}"
                args, problem = _parse_arguments(raw)
                if args is None:
                    out, err = {"error": problem}, True
                    result.tool_calls.append(ToolCall(name, {"_raw_arguments": raw}, out, err))
                else:
                    out, err = run_tool(name, dict(args))
                    result.tool_calls.append(ToolCall(name, dict(args), out, err))
                sent_calls.append({"id": call_id, "type": "function",
                                   "function": {"name": name,
                                                "arguments": raw if isinstance(raw, str)
                                                else json.dumps(raw or {})}})
                tool_messages.append({"role": "tool", "tool_call_id": call_id,
                                      "content": json.dumps(out, default=str)})
            # Only role/content/tool_calls go back: provider extras such as `reasoning` are dropped.
            messages.append({"role": "assistant", "content": message.get("content"), "tool_calls": sent_calls})
            messages.extend(tool_messages)
            continue

        if finish == "length":
            result.answer = content + " [truncated]"
            result.stop_reason = "max_tokens"
        elif finish == "content_filter":
            result.answer = "Sorry, I can't help with that question."
            result.stop_reason = "refusal"
        else:
            result.answer = content.strip()
            result.stop_reason = "end_turn"
        break
    else:
        result.answer = "I ran out of steps before finishing. Try a narrower question."
        result.stop_reason = "max_steps"

    result.seconds = round(time.time() - t0, 2)
    return result


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or "Give me an overview of the dataset."
    try:
        r = ask(q)
    except (ConfigError, OpenAICompatError) as e:
        sys.exit(f"Error: {e}")
    for c in r.tool_calls:
        print(f"  -> {c.name}({json.dumps(c.input)})")
    print("\n" + r.answer)
