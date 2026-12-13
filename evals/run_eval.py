"""Run the eval set.

  Tool level (no API key, free, runs in CI):
      python evals/run_eval.py tools --db data/shadow_budget.duckdb
    Runs each case's canonical tool call and checks the gold answer is in the
    output. Search cases report recall@10 and MRR. This catches broken SQL,
    bad name matching and retrieval regressions.

  Agent level (calls Claude, costs money):
      python evals/run_eval.py agent --limit 20             # smoke test
      python evals/run_eval.py agent --judge                # full run + LLM judge
    Asks the agent each question and scores:
      retrieval_hit         gold refs / entities appear in some tool output
      answer_correct        gold numbers (1% tolerance) and entities appear in the answer,
                            or, for unanswerable cases, the answer says the data isn't there
      citation_ok           every gold ref is cited in the answer
      numeric_faithfulness  share of numbers in the answer that appear in a tool output
                            (a number in the answer that no tool returned is a likely hallucination)
      judge_faithful        (--judge) an LLM judge finds no claim unsupported by the tool outputs

Writes evals/results/<mode>-<timestamp>.jsonl and a markdown summary.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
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


def judge(client, model: str, question: str, outputs: list, answer: str) -> dict:
    resp = client.messages.create(
        model=model, max_tokens=4000,
        messages=[{"role": "user", "content": JUDGE_PROMPT.format(
            question=question, outputs=json.dumps(outputs, default=str)[:60000], answer=answer)}],
        output_config={"effort": "low", "format": {"type": "json_schema", "schema": JUDGE_SCHEMA}},
    )
    if resp.stop_reason == "refusal":
        return {"faithful": None, "unsupported_claims": ["judge refused"]}
    text = next(b.text for b in resp.content if b.type == "text")
    return json.loads(text)


def run_agent_case(case: dict, client, use_judge: bool, judge_model: str) -> dict:
    from shadow_budget import agent

    g = case["gold"]
    r = agent.ask(case["question"], client=client)
    outputs = [c.output for c in r.tool_calls]
    blob = json.dumps(outputs, default=str)
    ans = r.answer
    res = {"id": case["id"], "category": case["category"], "question": case["question"],
           "answer": ans, "tools": [f"{c.name}({json.dumps(c.input)})" for c in r.tool_calls],
           "tokens": r.input_tokens + r.output_tokens, "seconds": r.seconds,
           "stop_reason": r.stop_reason}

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
    if use_judge:
        j = judge(client, judge_model, case["question"], outputs, ans)
        res["judge_faithful"] = j["faithful"]
        res["unsupported_claims"] = j["unsupported_claims"]
    return res


# ---------------------------------------------------------------- reporting

def summarize(results: list[dict], mode: str) -> str:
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
    lines = [f"| category | n | {' | '.join(cols)} |", "|---|---|" + "---|" * len(cols)]
    for cat, rows in by.items():
        lines.append(f"| {cat} | {len(rows)} | " + " | ".join(mean(rows, c) for c in cols) + " |")
    if mode == "agent":
        toks = sum(r["tokens"] for r in results)
        lines.append(f"\nTotal tokens: {toks:,}. Mean latency: "
                     f"{sum(r['seconds'] for r in results) / len(results):.1f}s")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["tools", "agent"])
    ap.add_argument("--cases", default=str(HERE / "cases.jsonl"))
    ap.add_argument("--db", default=None, help="DuckDB file (default: SB_DB_PATH or data/)")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--category", default=None)
    ap.add_argument("--judge", action="store_true", help="add the LLM faithfulness judge")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--min-pass", type=float, default=None,
                    help="exit non-zero if the overall pass/answer_correct rate is below this (CI gate)")
    args = ap.parse_args()

    if args.db:
        tools.use_database(args.db)
    cases = [json.loads(line) for line in Path(args.cases).read_text().splitlines() if line.strip()]
    if args.category:
        cases = [c for c in cases if c["category"] == args.category]
    if args.limit:
        cases = cases[: args.limit]

    t0 = time.time()
    if args.mode == "tools":
        results = [run_tool_case(c) for c in cases]
        key = "pass"
    else:
        import anthropic

        from shadow_budget.config import JUDGE_MODEL
        client = anthropic.Anthropic()
        with ThreadPoolExecutor(args.workers) as ex:
            results = list(ex.map(lambda c: run_agent_case(c, client, args.judge, JUDGE_MODEL), cases))
        key = "answer_correct"

    out_dir = HERE / "results"
    out_dir.mkdir(exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    (out_dir / f"{args.mode}-{stamp}.jsonl").write_text(
        "".join(json.dumps(r, default=str) + "\n" for r in results))
    summary = summarize(results, args.mode)
    (out_dir / f"{args.mode}-{stamp}.md").write_text(summary + "\n")
    print(summary)
    print(f"\n{len(results)} cases in {time.time() - t0:.1f}s")

    failures = [r["id"] for r in results if r.get(key) is False]
    if failures:
        print("Failed:", ", ".join(failures[:30]) + (" …" if len(failures) > 30 else ""))
    if args.min_pass is not None:
        rate = sum(bool(r.get(key)) for r in results) / len(results)
        if rate < args.min_pass:
            sys.exit(f"Pass rate {rate:.1%} is below the gate of {args.min_pass:.0%}")


if __name__ == "__main__":
    main()
