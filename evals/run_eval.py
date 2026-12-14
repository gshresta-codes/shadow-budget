"""Run the eval set.

  Tool level (no API key, free, runs in CI):
      python evals/run_eval.py tools --db data/shadow_budget.duckdb
    Runs each case's canonical tool call and checks the gold answer is in the
    output. Search cases report recall@10 and MRR. This catches broken SQL,
    bad name matching and retrieval regressions.

  Agent level (calls the model provider; Claude costs money):
      python evals/run_eval.py agent --limit 20             # smoke test
      python evals/run_eval.py agent --judge                # full run + LLM judge
      python evals/run_eval.py agent --per-category 5       # stratified subset (30 cases)
    The provider comes from SB_PROVIDER (anthropic by default, or openai_compat for a
    hosted OpenAI-compatible API such as the Groq free tier), the judge's from
    SB_JUDGE_PROVIDER. If a daily rate limit is hit or authentication fails, the run
    stops cleanly and writes the partial results.
    Asks the agent each question and scores:
      retrieval_hit         gold refs / entities appear in some tool output
      answer_correct        gold numbers (1% tolerance) and entities appear in the answer,
                            or, for unanswerable cases, the answer says the data isn't there
      citation_ok           every gold ref is cited in the answer
      numeric_faithfulness  share of numbers in the answer that appear in a tool output
                            (a number in the answer that no tool returned is a likely hallucination)
      judge_faithful        (--judge) an LLM judge finds no claim unsupported by the tool outputs

Writes evals/results/tools-<timestamp>.jsonl, or
evals/results/agent-<provider>-<model>-<timestamp>.jsonl, and a markdown summary.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from shadow_budget import tools  # noqa: E402

HERE = Path(__file__).resolve().parent

REASON_KEYWORDS = {
    "Unusually high value": ["high value", "unusually high", "standard deviation", "3 std", "large"],
    "Amended by more than 50%": ["amend"],
    "Negative contract value": ["negative"],
    "Single bid": ["single bid", "single-bid", "one bid", "sole", "1 bid"],
    "Isolation Forest": ["isolation forest", "machine learning", "ml ", "outlier", "model"],
}
ABSTAIN_PATTERNS = re.compile(
    r"(could ?n[o']t find|can ?n[o']t find|unable to find|no (record|contract|vendor|data|match|results?)"
    r"|not (in|found in|present in|included in) the (data|dataset|database)|does ?n[o']t (appear|exist)"
    r"|no contracts? (dated|from|in)|has no contracts|isn't in the|is not in the|there (are|were) no)",
    re.I)

NUM_RE = re.compile(r"\$?\s?(-?\d[\d,]*\.?\d*)\s*(billion|million|thousand|bn|[kmb])?\b", re.I)
SCALE = {"k": 1e3, "thousand": 1e3, "m": 1e6, "million": 1e6, "b": 1e9, "bn": 1e9, "billion": 1e9}


def numbers_in(text: str) -> list[float]:
    out = []
    for m in NUM_RE.finditer(text):
        raw = m.group(1).replace(",", "")
        if raw in ("", "-", ".") or re.fullmatch(r"(19|20)\d\d", raw):
            continue  # skip years
        try:
            v = float(raw)
        except ValueError:
            continue
        if m.group(2):
            v *= SCALE[m.group(2).lower()]
        out.append(v)
    return out


def close(a: float, b: float, rel: float = 0.01) -> bool:
    return abs(a - b) <= max(abs(b) * rel, 0.51)


def numbers_in_json(obj) -> list[float]:
    found = []
    if isinstance(obj, dict):
        for v in obj.values():
            found += numbers_in_json(v)
    elif isinstance(obj, list):
        for v in obj:
            found += numbers_in_json(v)
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        found.append(float(obj))
    return found



def mentions(text: str, entity: str) -> bool:
    t = " ".join(re.sub(r"[^a-z0-9 ]", " ", text.lower()).split())
    e = " ".join(re.sub(r"[^a-z0-9 ]", " ", entity.lower()).split())
    if e in t:
        return True
    core = re.sub(r"\b(inc|ltd|corp|limited|incorporated|corporation)\b", "", e).strip()
    return bool(core) and core in t


def reason_mentioned(text: str, reason: str) -> bool:
    for key, kws in REASON_KEYWORDS.items():
        if reason.startswith(key):
            return any(k in text.lower() for k in kws)
    return mentions(text, reason)


# ---------------------------------------------------------------- tool level

def run_tool_case(case: dict) -> dict:
    call = case["canonical_call"]
    out = getattr(tools, call["tool"])(**call["args"])
    g = case["gold"]
    blob = json.dumps(out, default=str)
    res = {"id": case["id"], "category": case["category"]}
    if g["abstain"]:
        res["pass"] = (out.get("found") is False) or (out.get("results") == []) or (
            out.get("by_year") == [] and "note" in out)
        return res
    if case["category"] == "search":
        got = [r["reference_number"] for r in out.get("results", [])]
        gold = set(g["refs"])
        res["recall@10"] = len(gold & set(got[:10])) / len(gold)
        ranks = [i + 1 for i, r in enumerate(got) if r in gold]
        res["mrr"] = 1 / ranks[0] if ranks else 0.0
        # Harder variant: the raw question as a free-text query, no filters.
        # Shows how much the agent's filter extraction matters.
        raw = [r["reference_number"] for r in tools.search_contracts(case["question"], limit=10)["results"]]
        res["recall@10_raw"] = len(gold & set(raw)) / len(gold)
        res["pass"] = res["recall@10"] == 1.0
        return res
    nums = numbers_in_json(out)
    ok_nums = all(any(close(n, g_) for n in nums) for g_ in g["numbers"])
    ok_refs = all(r in blob for r in g["refs"])
    if case["category"] == "anomaly_explain":
        flags = out.get("contract", {}).get("flags", [])
        ok_ents = set(flags) == set(g["entities"])
    else:
        ok_ents = all(mentions(blob, e) for e in g["entities"])
    res.update({"numbers_ok": ok_nums, "refs_ok": ok_refs, "entities_ok": ok_ents,
                "pass": ok_nums and ok_refs and ok_ents})
    return res


# ---------------------------------------------------------------- agent level

JUDGE_PROMPT = """You are checking an AI agent's answer for faithfulness.
The agent may only state facts that appear in its tool outputs below.
List every factual claim in the answer (numbers, names, dates, flags, counts)
that is NOT supported by the tool outputs. Rounding (e.g. $1.24M for 1,238,000)
and restating the disclaimer about flags are fine.

<question>{question}</question>
<tool_outputs>{outputs}</tool_outputs>
<answer>{answer}</answer>"""

JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "unsupported_claims": {"type": "array", "items": {"type": "string"}},
        "faithful": {"type": "boolean"},
    },
    "required": ["unsupported_claims", "faithful"],
    "additionalProperties": False,
}


JUDGE_JSON_INSTRUCTION = ('Reply with only a JSON object with the keys "unsupported_claims" '
                          '(an array of strings) and "faithful" (a boolean).')
JUDGE_INVALID = {"faithful": None, "unsupported_claims": ["judge returned invalid JSON"]}


def _judge_anthropic(client, model: str, prompt: str) -> dict:
    resp = client.messages.create(
        model=model, max_tokens=4000,
        messages=[{"role": "user", "content": prompt}],
        output_config={"effort": "low", "format": {"type": "json_schema", "schema": JUDGE_SCHEMA}},
    )
    usage = getattr(resp, "usage", None)
    tokens = {"judge_input_tokens": getattr(usage, "input_tokens", 0) or 0,
              "judge_output_tokens": getattr(usage, "output_tokens", 0) or 0}
    if resp.stop_reason == "refusal":
        return {"faithful": None, "unsupported_claims": ["judge refused"], **tokens}
    text = next(b.text for b in resp.content if b.type == "text")
    return {**json.loads(text), **tokens}


def parse_judge_json(text: str | None) -> dict:
    """The judge's verdict, or JUDGE_INVALID when the reply is not a JSON object with both keys."""
    try:
        data = json.loads(text or "")
    except (TypeError, ValueError):
        return dict(JUDGE_INVALID)
    if (not isinstance(data, dict) or not isinstance(data.get("faithful"), bool)
            or not isinstance(data.get("unsupported_claims"), list)):
        return dict(JUDGE_INVALID)
    return {"faithful": data["faithful"], "unsupported_claims": [str(c) for c in data["unsupported_claims"]]}


def _judge_openai_compat(client, model: str, prompt: str) -> dict:
    from shadow_budget import config

    resp = client.chat({
        "model": model,
        "messages": [{"role": "user", "content": prompt + "\n\n" + JUDGE_JSON_INSTRUCTION}],
        "response_format": {"type": "json_object"},
        "max_tokens": config.OPENAI_MAX_TOKENS,
    })
    usage = resp.get("usage") or {}
    message = ((resp.get("choices") or [{}])[0] or {}).get("message") or {}
    return {**parse_judge_json(message.get("content")),
            "judge_input_tokens": int(usage.get("prompt_tokens") or 0),
            "judge_output_tokens": int(usage.get("completion_tokens") or 0)}


def judge(client, model: str, question: str, outputs: list, answer: str, provider: str = "anthropic") -> dict:
    """Returns faithful, unsupported_claims, judge_input_tokens and judge_output_tokens."""
    prompt = JUDGE_PROMPT.format(question=question, outputs=json.dumps(outputs, default=str)[:60000], answer=answer)
    if provider == "openai_compat":
        return _judge_openai_compat(client, model, prompt)
    return _judge_anthropic(client, model, prompt)


STOP_MESSAGES = {"daily_limit": "daily rate limit", "auth_failed": "authentication failed"}


def stop_reason_for(exc: BaseException) -> str | None:
    """'daily_limit' or 'auth_failed' when the error means no later case can succeed, else None."""
    from shadow_budget.openai_compat import DailyLimitError, OpenAICompatError

    if isinstance(exc, DailyLimitError):
        return "daily_limit"
    if isinstance(exc, OpenAICompatError) and exc.status in (401, 403):
        return "auth_failed"
    try:
        import anthropic
    except ImportError:  # pragma: no cover - anthropic is a runtime dependency
        return None
    if isinstance(exc, anthropic.APIStatusError) and exc.status_code in (401, 403):
        return "auth_failed"
    return None


def run_agent_case(case: dict, client, judge_client=None, *, provider: str, model: str,
                   judge_provider: str | None = None, judge_model: str | None = None) -> dict:
    """Ask the agent one case and score it. The judge runs when judge_client is given.

    Agent failures propagate (the caller makes an error row or stops the run). Once the
    agent has answered, a scoring or judge failure is recorded in the row
    (`scoring_error` / `judge_error`) so the answer and its tokens are kept.
    """
    from shadow_budget import agent

    r = agent.ask(case["question"], client=client, model=model, provider=provider)
    outputs = [c.output for c in r.tool_calls]
    res = {"id": case["id"], "category": case["category"], "question": case["question"],
           "answer": r.answer, "tools": [f"{c.name}({json.dumps(c.input)})" for c in r.tool_calls],
           "provider": r.provider, "model": r.model or model,
           "tokens": r.input_tokens + r.output_tokens,
           "input_tokens": r.input_tokens, "output_tokens": r.output_tokens, "seconds": r.seconds,
           "stop_reason": r.stop_reason}
    try:
        res.update(score_answer(case, outputs, r.answer))
    except Exception as e:  # noqa: BLE001 - keep the paid answer even if scoring breaks
        res.update({"answer_correct": False, "retrieval_hit": None, "citation_ok": None,
                    "numeric_faithfulness": None, "scoring_error": f"{type(e).__name__}: {e}"})

    if judge_client is not None:
        res.update({"judge_model": judge_model, "judge_faithful": None, "unsupported_claims": [],
                    "judge_input_tokens": 0, "judge_output_tokens": 0})
        try:
            j = judge(judge_client, judge_model, case["question"], outputs, r.answer,
                      provider=judge_provider or "anthropic")
        except Exception as e:
            if stop_reason_for(e):
                raise
            res["judge_error"] = f"{type(e).__name__}: {e}"
        else:
            res["judge_faithful"] = j["faithful"]
            res["unsupported_claims"] = j["unsupported_claims"]
            res["judge_input_tokens"] = j.get("judge_input_tokens", 0)
            res["judge_output_tokens"] = j.get("judge_output_tokens", 0)
    return res


def score_answer(case: dict, outputs: list, ans: str) -> dict:
    """The deterministic metrics for one answer."""
    g = case["gold"]
    res: dict = {}
    blob = json.dumps(outputs, default=str)
    if g["abstain"]:
        res["answer_correct"] = bool(ABSTAIN_PATTERNS.search(ans))
        res["retrieval_hit"] = None
    else:
        hit_refs = all(x in blob for x in g["refs"])
        hit_ents = case["category"] == "anomaly_explain" or all(mentions(blob, e) for e in g["entities"])
        res["retrieval_hit"] = hit_refs and hit_ents
        nums = numbers_in(ans)
        ok_nums = all(any(close(n, x) for n in nums) for x in g["numbers"])
        if case["category"] == "anomaly_explain":
            ok_ents = all(reason_mentioned(ans, e) for e in g["entities"])
        else:
            ok_ents = all(mentions(ans, e) for e in g["entities"])
        if case["category"] == "search":
            ok_nums, ok_ents = True, any(x in ans for x in g["refs"])
        res["answer_correct"] = ok_nums and ok_ents

    res["citation_ok"] = all(x in ans for x in g["refs"]) if g["refs"] and case["category"] != "search" else None
    tool_nums = numbers_in_json(outputs)
    ans_nums = [n for n in numbers_in(ans) if abs(n) >= 100]  # ignore small counts/percentages
    res["numeric_faithfulness"] = (sum(any(close(n, t) for t in tool_nums) for n in ans_nums) / len(ans_nums)
                                   if ans_nums else 1.0)
    return res


def error_row(case: dict, exc: Exception, *, provider: str, model: str, seconds: float = 0.0,
              judge_model: str | None = None) -> dict:
    """A case where the agent itself failed: counted as not correct, every other metric unknown."""
    row = {"id": case["id"], "category": case["category"], "question": case["question"],
           "answer": "", "tools": [], "provider": provider, "model": model,
           "tokens": 0, "input_tokens": 0, "output_tokens": 0, "seconds": round(seconds, 2),
           "stop_reason": "error", "error": f"{type(exc).__name__}: {exc}",
           "answer_correct": False, "retrieval_hit": None, "citation_ok": None, "numeric_faithfulness": None}
    if judge_model:
        row.update({"judge_model": judge_model, "judge_faithful": None, "unsupported_claims": [],
                    "judge_input_tokens": 0, "judge_output_tokens": 0})
    return row


def run_agent_cases(cases: list[dict], client, judge_client=None, *, provider: str, model: str,
                    judge_provider: str | None = None, judge_model: str | None = None,
                    workers: int = 1) -> tuple[list[dict], str | None]:
    """Run every case; returns (rows in case-file order, stop reason or None).

    A daily limit or an authentication failure (401/403) from the agent or the judge
    sets a stop event: cases not yet started are skipped, cases already running finish
    (or are dropped if they hit the same error). The stop reason is 'daily_limit' or
    'auth_failed'. Any other agent exception becomes an error row and the run goes on.
    """
    stop = threading.Event()
    stops: list[str] = []
    rows: list[dict | None] = [None] * len(cases)

    def run(i: int, case: dict) -> None:
        if stop.is_set():
            return
        t0 = time.time()
        try:
            rows[i] = run_agent_case(case, client, judge_client, provider=provider, model=model,
                                     judge_provider=judge_provider, judge_model=judge_model)
        except Exception as e:  # noqa: BLE001 - one failed case must not discard the run
            reason = stop_reason_for(e)
            if reason:
                stops.append(reason)
                stop.set()
                return
            rows[i] = error_row(case, e, provider=provider, model=model, seconds=time.time() - t0,
                                judge_model=judge_model if judge_client is not None else None)

    with ThreadPoolExecutor(max(1, workers)) as ex:
        for f in [ex.submit(run, i, c) for i, c in enumerate(cases)]:
            f.result()
    return [r for r in rows if r is not None], (stops[0] if stops else None)


# ---------------------------------------------------------------- selection, cost, naming

def select_cases(cases: list[dict], category: str | None = None, per_category: int | None = None,
                 limit: int | None = None) -> list[dict]:
    """--category, then --per-category (first N of each category, file order), then --limit."""
    if category:
        cases = [c for c in cases if c["category"] == category]
    if per_category is not None:
        seen: dict[str, int] = defaultdict(int)
        picked = []
        for c in cases:
            if seen[c["category"]] < per_category:
                seen[c["category"]] += 1
                picked.append(c)
        cases = picked
    if limit:
        cases = cases[:limit]
    return cases


def default_workers(provider: str, workers: int | None = None, judge_provider: str | None = None) -> int:
    """--workers if given, else 1 when the agent or the judge is openai_compat (free-tier RPM/TPM
    limits) and 4 otherwise."""
    if workers is not None:
        return workers
    return 1 if "openai_compat" in (provider, judge_provider) else 4


# USD per million tokens (input, output). openai_compat models are assumed to be on a free tier.
PRICES_PER_MTOK = {
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-opus-5-5": (4.0, 20.0),
}
FREE_TIER_LABEL = "free tier assumed"


def model_cost(provider: str, model: str, input_tokens: int, output_tokens: int) -> float | None:
    """USD for one model's tokens: 0 for openai_compat, None when the model has no price."""
    if provider == "openai_compat":
        return 0.0
    price = PRICES_PER_MTOK.get(model)
    if price is None:
        return None
    return (input_tokens * price[0] + output_tokens * price[1]) / 1e6


def estimate_cost(provider: str, model: str, input_tokens: int, output_tokens: int,
                  judge_provider: str | None = None, judge_model: str | None = None,
                  judge_input_tokens: int = 0, judge_output_tokens: int = 0) -> float | None:
    """Agent plus judge cost in USD (judge tokens at the judge model's rate), or None if any part is unpriced."""
    parts = [model_cost(provider, model, input_tokens, output_tokens)]
    if judge_model:
        parts.append(model_cost(judge_provider or "anthropic", judge_model, judge_input_tokens, judge_output_tokens))
    return None if any(p is None for p in parts) else sum(parts)


def format_cost(cost: float | None, providers: list[str]) -> str:
    if cost is None:
        return "n/a"
    if all(p == "openai_compat" for p in providers):
        return f"${cost:.2f} ({FREE_TIER_LABEL})"
    if "openai_compat" in providers:
        return f"${cost:.2f} (openai_compat part: {FREE_TIER_LABEL})"
    return f"${cost:.2f}"


def model_slug(model: str) -> str:
    return re.sub(r"[^A-Za-z0-9.-]", "_", model)


def result_stem(mode: str, stamp: str, provider: str | None = None, model: str | None = None) -> str:
    """tools-<stamp>, or agent-<provider>-<model-slug>-<stamp>."""
    if mode == "agent":
        return f"agent-{provider}-{model_slug(model or '')}-{stamp}"
    return f"{mode}-{stamp}"


# ---------------------------------------------------------------- reporting

def summary_header(results: list[dict], meta: dict) -> list[str]:
    """The agent-run header: provider, models, cases run, errors, tokens and estimated cost."""
    provider, model = meta["provider"], meta["model"]
    judge_provider, judge_model = meta.get("judge_provider"), meta.get("judge_model")
    lines = [f"Provider: {provider}"]
    if provider == "openai_compat":
        lines.append(f"Base URL: {meta.get('base_url', '')}")
        if meta.get("reasoning_effort"):
            lines.append(f"Reasoning effort: {meta['reasoning_effort']}")
    lines.append(f"Model: {model}")
    if judge_model:
        lines.append(f"Judge: {judge_provider} / {judge_model}")
    reason = STOP_MESSAGES.get(meta.get("stop_reason") or "")
    stopped = f" (stopped: {reason})" if reason else ""
    lines.append(f"Cases: {len(results)} of {meta.get('selected', len(results))} run{stopped}")
    lines.append(f"Errors: {sum(1 for r in results if r.get('error'))}")
    judge_errors = sum(1 for r in results if r.get("judge_error"))
    scoring_errors = sum(1 for r in results if r.get("scoring_error"))
    if judge_errors or scoring_errors:
        lines.append(f"Judge errors: {judge_errors}, scoring errors: {scoring_errors} (answers kept)")
    tin = sum(r.get("input_tokens", 0) for r in results)
    tout = sum(r.get("output_tokens", 0) for r in results)
    jin = sum(r.get("judge_input_tokens", 0) for r in results)
    jout = sum(r.get("judge_output_tokens", 0) for r in results)
    lines.append(f"Tokens: input {tin:,}, output {tout:,}, judge {jin + jout:,} "
                 f"(judge input {jin:,}, judge output {jout:,})")
    cost = estimate_cost(provider, model, tin, tout, judge_provider, judge_model, jin, jout)
    providers = [provider] + ([judge_provider or "anthropic"] if judge_model else [])
    lines.append(f"Estimated cost: {format_cost(cost, providers)}")
    return lines


def summarize(results: list[dict], mode: str, meta: dict | None = None) -> str:
    by = defaultdict(list)
    for r in results:
        by[r["category"]].append(r)
    by["ALL"] = results

    def mean(rows, key):
        vals = [r[key] for r in rows if r.get(key) is not None]
        return f"{sum(vals) / len(vals):.1%}" if vals else "–"

    if mode == "tools":
        cols = ["pass", "recall@10", "mrr", "recall@10_raw"]
    else:
        cols = ["retrieval_hit", "answer_correct", "citation_ok", "numeric_faithfulness", "judge_faithful"]
    lines = summary_header(results, meta) + [""] if mode == "agent" and meta else []
    lines += [f"| category | n | {' | '.join(cols)} |", "|---|---|" + "---|" * len(cols)]
    for cat, rows in by.items():
        lines.append(f"| {cat} | {len(rows)} | " + " | ".join(mean(rows, c) for c in cols) + " |")
    if mode == "agent":
        toks = sum(r["tokens"] for r in results)
        latency = sum(r["seconds"] for r in results) / len(results) if results else 0.0
        lines.append(f"\nTotal tokens: {toks:,}. Mean latency: {latency:.1f}s")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["tools", "agent"])
    ap.add_argument("--cases", default=str(HERE / "cases.jsonl"))
    ap.add_argument("--db", default=None, help="DuckDB file (default: SB_DB_PATH or data/)")
    ap.add_argument("--limit", type=int, default=None, help="run at most N cases (applied last)")
    ap.add_argument("--category", default=None)
    ap.add_argument("--per-category", type=int, default=None, metavar="N",
                    help="first N cases of each category in file order (after --category, before --limit)")
    ap.add_argument("--judge", action="store_true", help="add the LLM faithfulness judge")
    ap.add_argument("--workers", type=int, default=None,
                    help="parallel cases (default depends on the providers: 1 if the agent or judge is openai_compat, "
                         "else 4)")
    ap.add_argument("--min-pass", type=float, default=None,
                    help="exit non-zero if the overall pass/answer_correct rate is below this (CI gate)")
    args = ap.parse_args()

    if args.db:
        tools.use_database(args.db)
    all_cases = [json.loads(line) for line in Path(args.cases).read_text().splitlines() if line.strip()]
    cases = select_cases(all_cases, args.category, args.per_category, args.limit)

    t0 = time.time()
    stamp = time.strftime("%Y%m%d-%H%M%S")
    stop_reason = None
    if args.mode == "tools":
        results = [run_tool_case(c) for c in cases]
        key = "pass"
        stem = result_stem("tools", stamp)
        summary = summarize(results, "tools")
    else:
        from shadow_budget import agent, config

        # Model and provider always travel together, so a Claude model id never reaches another API.
        provider, model = config.AGENT_PROVIDER, config.AGENT_MODEL
        judge_provider = config.JUDGE_PROVIDER if args.judge else None
        judge_model = config.JUDGE_MODEL if args.judge else None
        try:
            client = agent.make_client(provider)
            judge_client = None
            if args.judge:
                judge_client = client if judge_provider == provider else agent.make_client(judge_provider)
        except config.ConfigError as e:
            sys.exit(f"Error: {e}")
        workers = default_workers(provider, args.workers, judge_provider)
        results, stop_reason = run_agent_cases(cases, client, judge_client, provider=provider, model=model,
                                               judge_provider=judge_provider, judge_model=judge_model,
                                               workers=workers)
        key = "answer_correct"
        stem = result_stem("agent", stamp, provider, model)
        meta = {"provider": provider, "model": model, "base_url": config.OPENAI_BASE_URL,
                "reasoning_effort": config.OPENAI_REASONING_EFFORT,
                "judge_provider": judge_provider, "judge_model": judge_model,
                "selected": len(cases), "stop_reason": stop_reason}
        summary = summarize(results, "agent", meta)

    out_dir = HERE / "results"
    out_dir.mkdir(exist_ok=True)
    (out_dir / f"{stem}.jsonl").write_text("".join(json.dumps(r, default=str) + "\n" for r in results))
    (out_dir / f"{stem}.md").write_text(summary + "\n")
    print(summary)
    print(f"\n{len(results)} cases in {time.time() - t0:.1f}s")
    if stop_reason:
        print(f"Stopped early: {STOP_MESSAGES[stop_reason]} after {len(results)} of {len(cases)} cases")

    failures = [r["id"] for r in results if r.get(key) is False]
    if failures:
        print("Failed:", ", ".join(failures[:30]) + (" …" if len(failures) > 30 else ""))
    if stop_reason == "auth_failed":
        sys.exit("Authentication failed: check the API key for the agent and judge providers.")
    if args.min_pass is not None:
        rate = sum(bool(r.get(key)) for r in results) / len(results) if results else 0.0
        if rate < args.min_pass:
            sys.exit(f"Pass rate {rate:.1%} is below the gate of {args.min_pass:.0%}")


if __name__ == "__main__":
    main()
