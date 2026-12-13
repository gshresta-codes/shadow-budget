"""The agent's tools: plain Python functions over the DuckDB file.

The MCP server (mcp_server.py) and the Claude agent (agent.py) both expose
exactly these functions, so there is one definition of what each tool does.

Every result is JSON-serialisable and carries the reference numbers it was
built from, so an answer can be checked against its sources (see evals/).
All queries are parameterised and read-only.
"""
from __future__ import annotations

import datetime as dt
import decimal
import threading
from typing import Any

import duckdb

from shadow_budget import retrieval
from shadow_budget.anomalies import FLAG_COLUMNS, REASON_TEXT
from shadow_budget.config import DB_PATH

FLAG_TYPES = {
    "high_value": "flag_high_value",
    "high_amendment": "flag_high_amendment",
    "negative_value": "flag_negative_value",
    "single_bid": "flag_single_bid",
    "ml_outlier": "is_ml_anomaly",
}

DISCLAIMER = ("Flags are statistical signals that a contract is unusual, "
              "not findings of wrongdoing.")

_local = threading.local()
_db_path = str(DB_PATH)


def use_database(path: str) -> None:
    """Point the tools at another DuckDB file (tests and evals use this)."""
    global _db_path
    _db_path = str(path)
    _local.__dict__.clear()


def _con() -> duckdb.DuckDBPyConnection:
    con = getattr(_local, "con", None)
    if con is None or getattr(_local, "path", None) != _db_path:
        con = duckdb.connect(_db_path, read_only=True)
        _local.con, _local.path = con, _db_path
    return con


def _clean(v: Any) -> Any:
    if isinstance(v, decimal.Decimal):
        return float(v)
    if isinstance(v, (dt.datetime, dt.date)):
        return v.date().isoformat() if isinstance(v, dt.datetime) else v.isoformat()
    if isinstance(v, float) and v != v:  # NaN
        return None
    return v


def _rows(sql: str, params: list | None = None) -> list[dict]:
    cur = _con().execute(sql, params or [])
    cols = [d[0] for d in cur.description]
    return [{c: _clean(v) for c, v in zip(cols, r, strict=False)} for r in cur.fetchall()]


def _match_name(column: str, table: str, name: str, limit: int = 5) -> list[str]:
    """Exact (case-insensitive) match first, then substring, then fuzzy."""
    name = name.strip()
    exact = _rows(f"SELECT DISTINCT {column} AS n FROM {table} WHERE upper({column}) = upper(?)", [name])
    if exact:
        return [exact[0]["n"]]
    sub = _rows(f"""SELECT {column} AS n, count(*) AS c FROM {table}
                    WHERE {column} ILIKE '%' || ? || '%' GROUP BY 1 ORDER BY c DESC LIMIT ?""",
                [name, limit])
    if sub:
        return [r["n"] for r in sub]
    fuzzy = _rows(f"""SELECT n FROM (
                        SELECT DISTINCT {column} AS n FROM {table})
                      WHERE jaro_winkler_similarity(upper(n), upper(?)) > 0.88
                      ORDER BY jaro_winkler_similarity(upper(n), upper(?)) DESC LIMIT ?""",
                  [name, name, limit])
    return [r["n"] for r in fuzzy]


CONTRACT_COLS = """reference_number, vendor_name_clean AS vendor, department_name_en AS department,
    contract_date, contract_value, original_value, amendment_value, number_of_bids,
    solicitation_procedure, description_en AS description"""


# ---------------------------------------------------------------- tools

def dataset_overview() -> dict:
    """Totals for the whole dataset: contract count, total spend, date range,
    number of vendors and departments, and how many contracts each anomaly
    detector flagged. Call this for scope questions or before saying data is missing."""
    o = _rows("""SELECT count(*) AS contracts, round(sum(contract_value), 2) AS total_spend,
                        min(contract_date) AS first_contract_date, max(contract_date) AS last_contract_date,
                        count(DISTINCT vendor_name_clean) AS vendors,
                        count(DISTINCT department_name_en) AS departments
                 FROM stg_contracts""")[0]
    flags = _rows("SELECT " + ", ".join(f"sum({c}) AS {c}" for c in FLAG_COLUMNS)
                  + ", count(*) AS any_flag FROM anomaly_flags")[0]
    src = _rows("SELECT source_file FROM build_info")
    o["flag_counts"] = flags
    o["source_file"] = src[0]["source_file"] if src else None
    o["note"] = DISCLAIMER
    return o


def search_contracts(query: str, department: str | None = None, vendor: str | None = None,
                     year_from: int | None = None, year_to: int | None = None,
                     min_value: float | None = None, limit: int = 10) -> dict:
    """Find contracts whose description, vendor or department matches a free-text
    query (for example "helicopter maintenance" or "cloud hosting"). Optional
    filters narrow by department, vendor, contract year range and minimum value.
    Returns up to `limit` contracts (max 25), best match first."""
    limit = max(1, min(int(limit), 25))
    idx = retrieval.get_index(_con(), _db_path)
    where, params = [], []
    if department:
        where.append("department_name_en ILIKE '%' || ? || '%'"); params.append(department)
    if vendor:
        where.append("vendor_name_clean ILIKE '%' || ? || '%'"); params.append(vendor)
    if year_from is not None:
        where.append("year(contract_date) >= ?"); params.append(int(year_from))
    if year_to is not None:
        where.append("year(contract_date) <= ?"); params.append(int(year_to))
    if min_value is not None:
        where.append("contract_value >= ?"); params.append(float(min_value))
    candidates = None
    if where:  # filter first, then rank only the rows that pass
        candidates = _con().execute(f"SELECT row_id FROM stg_contracts WHERE {' AND '.join(where)}",
                                    params).fetchnumpy()["row_id"]
    hits = idx.search(query, k=limit, candidates=candidates)
    if not hits:
        return {"query": query, "results": [], "note": "No contract matched the query and filters."}
    score = dict(hits)
    rows = _rows(f"SELECT row_id, {CONTRACT_COLS} FROM stg_contracts WHERE row_id IN (SELECT unnest(?))",
                 [list(score)])
    for r in rows:
        r["match_score"] = round(score[r.pop("row_id")], 4)
    rows.sort(key=lambda r: -r["match_score"])
    return {"query": query, "results": rows[:limit]}


def get_contract(reference_number: str) -> dict:
    """Full details of one contract by its reference number, including any
    anomaly flags and the reasons for them."""
    rows = _rows(f"""SELECT {CONTRACT_COLS}, contract_period_start, delivery_date,
                            contract_duration_days, country_of_vendor, reporting_period
                     FROM stg_contracts WHERE reference_number = ?""", [reference_number.strip()])
    if not rows:
        return {"found": False, "reference_number": reference_number,
                "note": "No contract with this reference number is in the dataset."}
    c = rows[0]
    f = _rows("SELECT * FROM anomaly_flags WHERE reference_number = ?", [c["reference_number"]])
    c["flagged"] = bool(f)
    c["flags"] = [REASON_TEXT[col] for col in FLAG_COLUMNS if f and f[0][col] == 1]
    return {"found": True, "contract": c, "note": DISCLAIMER if f else None}


def vendor_profile(vendor_name: str) -> dict:
    """Summary of one vendor: contract count, total and average value, amendment
    rate, departments served, its largest contracts and how many were flagged.
    Accepts partial or slightly misspelled names and says which vendor it matched."""
    matches = _match_name("vendor_name_clean", "mart_vendor_summary", vendor_name)
    if not matches:
        return {"found": False, "vendor_query": vendor_name,
                "note": "No vendor with a similar name is in the dataset."}
    v = matches[0]
    summary = _rows("""SELECT vendor_name_clean AS vendor, sum(total_contracts) AS total_contracts,
                              round(sum(total_spend), 2) AS total_spend,
                              round(sum(total_spend) / sum(total_contracts), 2) AS avg_contract_value,
                              sum(total_amendments) AS total_amendments,
                              round(sum(total_amendments) / sum(total_contracts) * 100, 2) AS amendment_rate_pct
                       FROM mart_vendor_summary WHERE vendor_name_clean = ? GROUP BY 1""", [v])[0]
    depts = _rows("""SELECT department_name_en AS department, count(*) AS contracts,
                            round(sum(contract_value), 2) AS spend
                     FROM stg_contracts WHERE vendor_name_clean = ?
                     GROUP BY 1 ORDER BY spend DESC LIMIT 10""", [v])
    top = _rows(f"""SELECT {CONTRACT_COLS} FROM stg_contracts WHERE vendor_name_clean = ?
                    ORDER BY contract_value DESC LIMIT 5""", [v])
    flagged = _rows("SELECT count(*) AS n FROM anomaly_flags WHERE vendor_name_clean = ?", [v])[0]["n"]
    summary.update(departments_served=len(depts), top_departments=depts,
                   largest_contracts=top, flagged_contracts=flagged)
    return {"found": True, "matched_vendor": v,
            "other_possible_matches": matches[1:], "profile": summary}


def department_spend(department: str, year: int | None = None) -> dict:
    """Spending for one federal department: total and contract count per year
    (or for one `year`), and its top vendors. Accepts partial department names."""
    matches = _match_name("department_name_en", "stg_contracts", department)
    if not matches:
        return {"found": False, "department_query": department,
                "note": "No department with a similar name is in the dataset."}
    d = matches[0]
    yr = " AND year(contract_date) = ?" if year is not None else ""
    params = [d] + ([int(year)] if year is not None else [])
    by_year = _rows(f"""SELECT year(contract_date) AS year, count(*) AS contracts,
                               round(sum(contract_value), 2) AS total_spend
                        FROM stg_contracts WHERE department_name_en = ?{yr}
                        GROUP BY 1 ORDER BY 1""", params)
    vendors = _rows(f"""SELECT vendor_name_clean AS vendor, count(*) AS contracts,
                               round(sum(contract_value), 2) AS spend
                        FROM stg_contracts WHERE department_name_en = ?{yr}
                        GROUP BY 1 ORDER BY spend DESC LIMIT 10""", params)
    total = round(sum(r["total_spend"] for r in by_year), 2)
    out = {"found": True, "matched_department": d, "other_possible_matches": matches[1:],
           "year": year, "total_spend": total,
           "contracts": sum(r["contracts"] for r in by_year),
           "by_year": by_year, "top_vendors": vendors}
    if year is not None and not by_year:
        out["note"] = f"{d} has no contracts dated {year} in the dataset."
    return out


def list_anomalies(flag_type: str | None = None, department: str | None = None,
                   vendor: str | None = None, limit: int = 15) -> dict:
    """Flagged contracts, largest value first. `flag_type` is one of
    high_value, high_amendment, negative_value, single_bid, ml_outlier.
    Optional department and vendor filters accept partial names."""
    limit = max(1, min(int(limit), 50))
    where, params = ["1=1"], []
    if flag_type:
        col = FLAG_TYPES.get(flag_type.strip().lower())
        if not col:
            return {"error": f"Unknown flag_type {flag_type!r}. Use one of {sorted(FLAG_TYPES)}."}
        where.append(f"{col} = 1")
    if department:
        where.append("department_name_en ILIKE '%' || ? || '%'"); params.append(department)
    if vendor:
        where.append("vendor_name_clean ILIKE '%' || ? || '%'"); params.append(vendor)
    w = " AND ".join(where)
    total = _rows(f"SELECT count(*) AS n FROM anomaly_flags WHERE {w}", params)[0]["n"]
    rows = _rows(f"""SELECT reference_number, vendor_name_clean AS vendor, department_name_en AS department,
                            contract_date, contract_value, original_value, amendment_value, flag_reasons
                     FROM anomaly_flags WHERE {w} ORDER BY contract_value DESC LIMIT ?""", params + [limit])
    return {"total_matching": total, "showing": len(rows), "results": rows, "note": DISCLAIMER}


TOOLS = [dataset_overview, search_contracts, get_contract, vendor_profile,
         department_spend, list_anomalies]
