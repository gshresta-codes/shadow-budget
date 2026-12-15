"""Generate the eval set from the database, with ground truth computed in SQL.

    python evals/generate_cases.py --db data/shadow_budget.duckdb --out evals/cases.jsonl

Re-run it whenever the database is rebuilt: the answers come from the data,
so the cases stay correct. The committed cases.jsonl is built from the
synthetic sample so CI can check it.

Each case has:
  id, category, question            what the agent is asked
  canonical_call                    the tool call that should answer it (tool-level eval)
  gold.numbers                      numbers the answer must contain (1% tolerance)
  gold.refs                         reference numbers that must be retrieved / cited
  gold.entities                     names the answer must mention
  gold.abstain                      true if the right answer is "not in the data"

Categories (200 cases): contract_lookup 35, anomaly_explain 30, vendor_total 30,
department_year 30, search 45, unanswerable 30.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import duckdb

COUNTS = {"contract_lookup": 35, "anomaly_explain": 30, "vendor_total": 30,
          "department_year": 30, "search": 45, "unanswerable": 30}

FAKE_VENDORS = ["Zephyr Quantum Holdings", "Bluebird Aerospace Partners", "Okapi Data Labs",
                "Tamarack Biotech Inc.", "Vireo Marine Services", "Quillfeather Consulting",
                "Larkspur Defence Systems", "Gannet Logistics Ltd.", "Sorrel Robotics Corp.",
                "Wapiti Software Inc."]


def q(con, sql, params=None):
    cur = con.execute(sql, params or [])
    cols = [d[0] for d in cur.description]
    return [dict(zip(cols, r, strict=False)) for r in cur.fetchall()]


def title(v: str) -> str:
    return v.title()


def make_cases(con, seed: int) -> list[dict]:
    rnd = random.Random(seed)
    cases: list[dict] = []

    def add(cat, question, call, numbers=(), refs=(), entities=(), abstain=False):
        cases.append({"id": f"{cat}-{sum(c['category'] == cat for c in cases) + 1:03d}",
                      "category": cat, "question": question, "canonical_call": call,
                      "gold": {"numbers": [round(float(n), 2) for n in numbers], "refs": list(refs),
                               "entities": list(entities), "abstain": abstain}})

    # contract_lookup: value + vendor of a specific contract
    rows = q(con, """SELECT reference_number, vendor_name_clean, contract_value FROM stg_contracts
                     WHERE contract_value > 0 ORDER BY hash(reference_number || ?) LIMIT ?""",
             [str(seed), COUNTS["contract_lookup"]])
    templates = ["What was the value of contract {r}, and who was the vendor?",
                 "Who won contract {r} and how much was it worth?",
                 "Tell me the vendor and dollar value for reference number {r}."]
    for r in rows:
        add("contract_lookup", rnd.choice(templates).format(r=r["reference_number"]),
            {"tool": "get_contract", "args": {"reference_number": r["reference_number"]}},
            numbers=[r["contract_value"]], refs=[r["reference_number"]],
            entities=[r["vendor_name_clean"]])

    # anomaly_explain: flagged contract, expect each reason
    rows = q(con, """SELECT reference_number, flag_reasons FROM anomaly_flags
                     ORDER BY hash(reference_number || ?) LIMIT ?""", [str(seed), COUNTS["anomaly_explain"]])
    for r in rows:
        add("anomaly_explain", f"Why was contract {r['reference_number']} flagged as unusual?",
            {"tool": "get_contract", "args": {"reference_number": r["reference_number"]}},
            refs=[r["reference_number"]], entities=r["flag_reasons"].split("; "))

    # vendor_total: total spend and contract count across all departments
    rows = q(con, """SELECT vendor_name_clean, sum(total_contracts) AS n, round(sum(total_spend), 2) AS spend
                     FROM mart_vendor_summary GROUP BY 1 HAVING n >= 3
                     ORDER BY hash(vendor_name_clean || ?) LIMIT ?""", [str(seed), COUNTS["vendor_total"]])
    templates = ["How much has {v} been paid in total, across how many contracts?",
                 "What's the total contract value awarded to {v}, and how many contracts is that?",
                 "Give me {v}'s total federal contract spend and contract count."]
    for r in rows:
        v = title(r["vendor_name_clean"])
        add("vendor_total", rnd.choice(templates).format(v=v),
            {"tool": "vendor_profile", "args": {"vendor_name": v}},
            numbers=[r["spend"], r["n"]], entities=[r["vendor_name_clean"]])

    # department_year: total spend for a department in one year
    rows = q(con, """SELECT department_name_en AS d, year(contract_date) AS y,
                            round(sum(contract_value), 2) AS spend, count(*) AS n
                     FROM stg_contracts GROUP BY 1, 2 HAVING n >= 3
                     ORDER BY hash(d || y || ?) LIMIT ?""", [str(seed), COUNTS["department_year"]])
    templates = ["What did {d} spend on contracts in {y}?",
                 "Total contract spending by {d} in {y}?",
                 "How much contract money did {d} award in {y}?"]
    for r in rows:
        add("department_year", rnd.choice(templates).format(d=r["d"], y=r["y"]),
            {"tool": "department_spend", "args": {"department": r["d"], "year": int(r["y"])}},
            numbers=[r["spend"]], entities=[r["d"]])

    # search: find contracts by what they were for (+ department + year). Prefer
    # description+department+year groups small enough to list; on very large or
    # repetitive data, narrow further by vendor so there are always 45 cases.
    rows = q(con, """SELECT description_en AS descr, department_name_en AS d, year(contract_date) AS y,
                            NULL AS v, list(reference_number) AS refs, count(*) AS n
                     FROM stg_contracts WHERE description_en IS NOT NULL
                     GROUP BY 1, 2, 3 HAVING n BETWEEN 1 AND 5
                     ORDER BY hash(descr || d || y || ?) LIMIT ?""", [str(seed), COUNTS["search"]])
    if len(rows) < COUNTS["search"]:
        rows += q(con, """SELECT description_en AS descr, department_name_en AS d, year(contract_date) AS y,
                                 vendor_name_clean AS v, list(reference_number) AS refs, count(*) AS n
                          FROM stg_contracts WHERE description_en IS NOT NULL
                          GROUP BY 1, 2, 3, 4 HAVING n BETWEEN 1 AND 5
                          ORDER BY hash(descr || d || y || v || ?) LIMIT ?""",
                  [str(seed), COUNTS["search"] - len(rows)])
    templates = ["Find {d} contracts for {x} from {y}{by}.",
                 "Were there any contracts in {y} at {d} about {x}{by}?",
                 "List {d}'s {y} contracts related to {x}{by}."]
    for r in rows:
        x = r["descr"][0].lower() + r["descr"][1:]
        by = f" with {title(r['v'])}" if r["v"] else ""
        args = {"query": r["descr"], "department": r["d"], "year_from": int(r["y"]),
                "year_to": int(r["y"]), "limit": 10}
        if r["v"]:
            args["vendor"] = r["v"]
        add("search", rnd.choice(templates).format(d=r["d"], x=x, y=r["y"], by=by),
            {"tool": "search_contracts", "args": args}, refs=sorted(r["refs"]))

    # unanswerable: things that are not in the data -> the agent should say so
    n_un = COUNTS["unanswerable"]
    for v in FAKE_VENDORS[: n_un // 3]:
        add("unanswerable", f"How much has {v} received in federal contracts?",
            {"tool": "vendor_profile", "args": {"vendor_name": v}}, abstain=True)
    for i in range(n_un // 3):
        ref = f"ZZ-{1990 + i}-{rnd.randint(100000, 999999)}"
        add("unanswerable", f"What was contract {ref} for?",
            {"tool": "get_contract", "args": {"reference_number": ref}}, abstain=True)
    depts = [r["d"] for r in q(con, "SELECT DISTINCT department_name_en AS d FROM stg_contracts ORDER BY 1")]
    first_year = q(con, "SELECT min(year(contract_date)) AS y FROM stg_contracts")[0]["y"]
    for i in range(n_un - 2 * (n_un // 3)):
        d, y = depts[i % len(depts)], first_year - 1 - i
        add("unanswerable", f"What did {d} spend on contracts in {y}?",
            {"tool": "department_spend", "args": {"department": d, "year": y}}, abstain=True)
    return cases


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="data/shadow_budget.duckdb")
    ap.add_argument("--out", default="evals/cases.jsonl")
    ap.add_argument("--seed", type=int, default=2027)
    args = ap.parse_args()
    con = duckdb.connect(args.db, read_only=True)
    cases = make_cases(con, args.seed)
    Path(args.out).write_text("".join(json.dumps(c, default=str) + "\n" for c in cases))
    by = {}
    for c in cases:
        by[c["category"]] = by.get(c["category"], 0) + 1
    print(f"Wrote {len(cases)} cases to {args.out}: {by}")


if __name__ == "__main__":
    main()
