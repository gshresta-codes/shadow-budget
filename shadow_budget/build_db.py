"""Build the portable DuckDB file the agent and API read from.

    python -m shadow_budget.build_db --csv data/contracts.csv          # real data
    python -m shadow_budget.build_db                                    # synthetic sample

Steps mirror the original MySQL pipeline:
  raw_contracts        <- ingestion/fetch_contracts.py cleaning rules
  stg_contracts        <- dbt_project/models/staging/stg_contracts.sql (DuckDB dialect)
  mart_vendor_summary  <- dbt_project/models/marts/mart_vendor_summary.sql
  anomaly_flags        <- shadow_budget/anomalies.py (same rules + Isolation Forest)

Why DuckDB: a single file that ships inside the Docker image, so the public
deploy needs no database server. The MySQL path still works for local use.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import duckdb

from shadow_budget import anomalies, retrieval
from shadow_budget.config import DB_PATH, SAMPLE_CSV

RAW_SQL = """
CREATE OR REPLACE TABLE raw_contracts AS
WITH src AS (
    SELECT * FROM read_csv(?, all_varchar = true, header = true, ignore_errors = true)
),
typed AS (
    SELECT
        trim(reference_number)                 AS reference_number,
        trim(vendor_name)                      AS vendor_name,
        trim(vendor_postal_code)               AS vendor_postal_code,
        trim(buyer_name)                       AS buyer_name,
        try_cast(contract_date AS DATE)        AS contract_date,
        trim(description_en)                   AS description_en,
        try_cast(contract_period_start AS DATE) AS contract_period_start,
        try_cast(delivery_date AS DATE)        AS delivery_date,
        try_cast(regexp_replace(contract_value, '[$,]', '', 'g') AS DOUBLE) AS contract_value,
        try_cast(regexp_replace(original_value, '[$,]', '', 'g') AS DOUBLE) AS original_value,
        try_cast(regexp_replace(amendment_value, '[$,]', '', 'g') AS DOUBLE) AS amendment_value,
        trim(solicitation_procedure)           AS solicitation_procedure,
        trim(limited_tendering_reason)         AS limited_tendering_reason,
        try_cast(number_of_bids AS DOUBLE)     AS number_of_bids,
        trim(award_criteria)                   AS award_criteria,
        trim(owner_org_title)                  AS owner_org_title,
        trim(country_of_vendor)                AS country_of_vendor,
        trim(instrument_type)                  AS instrument_type,
        trim(reporting_period)                 AS reporting_period
    FROM src
)
SELECT * REPLACE (
    coalesce(amendment_value, 0)               AS amendment_value,
    coalesce(original_value, contract_value)   AS original_value
)
FROM typed
WHERE contract_value IS NOT NULL AND contract_value != 0
  AND vendor_name IS NOT NULL AND vendor_name != ''
  AND contract_date IS NOT NULL
"""

STG_SQL = """
CREATE OR REPLACE TABLE stg_contracts AS
SELECT
    -- row_id: position in the search index (0-based), so filters can hand the
    -- ranker row positions instead of reference numbers
    CAST(row_number() OVER (ORDER BY reference_number, contract_date, vendor_name, contract_value) - 1
         AS INTEGER)                                AS row_id,
    reference_number,
    vendor_name,
    upper(trim(vendor_name))                         AS vendor_name_clean,
    vendor_postal_code,
    buyer_name,
    contract_date,
    contract_period_start,
    delivery_date,
    CAST(contract_value AS DECIMAL(20,2))            AS contract_value,
    CAST(original_value AS DECIMAL(20,2))            AS original_value,
    CAST(amendment_value AS DECIMAL(20,2))           AS amendment_value,
    solicitation_procedure,
    limited_tendering_reason,
    number_of_bids,
    award_criteria,
    owner_org_title,
    trim(split_part(owner_org_title, '|', 1))        AS department_name_en,
    country_of_vendor,
    instrument_type,
    reporting_period,
    description_en,
    CASE WHEN amendment_value > 0 THEN 1 ELSE 0 END  AS has_amendment,
    CASE WHEN contract_value > original_value
         THEN round(contract_value - original_value, 2) ELSE 0 END AS value_increase,
    date_diff('day', contract_period_start, delivery_date) AS contract_duration_days
FROM raw_contracts
"""

MART_SQL = """
CREATE OR REPLACE TABLE mart_vendor_summary AS
SELECT
    vendor_name_clean,
    country_of_vendor,
    count(*)                                   AS total_contracts,
    round(sum(contract_value), 2)              AS total_spend,
    round(avg(contract_value), 2)              AS avg_contract_value,
    round(max(contract_value), 2)              AS max_contract_value,
    sum(has_amendment)                         AS total_amendments,
    round(sum(amendment_value), 2)             AS total_amendment_value,
    count(DISTINCT department_name_en)         AS departments_served,
    round(avg(contract_duration_days), 0)      AS avg_contract_duration_days,
    round(sum(has_amendment) / count(*) * 100, 2) AS amendment_rate_pct
FROM stg_contracts
GROUP BY vendor_name_clean, country_of_vendor
ORDER BY total_spend DESC
"""


def build(csv_path: Path, db_path: Path) -> dict:
    t0 = time.time()
    db_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = db_path.with_suffix(".building")
    tmp.unlink(missing_ok=True)
    con = duckdb.connect(str(tmp))
    con.execute("SET enable_progress_bar = false")
    con.execute(RAW_SQL, [str(csv_path)])
    con.execute(STG_SQL)
    con.execute(MART_SQL)

    df = con.execute("""
        SELECT reference_number, vendor_name_clean, department_name_en, contract_date,
               contract_value, original_value, amendment_value, value_increase,
               has_amendment, contract_duration_days, number_of_bids
        FROM stg_contracts
    """).df()
    flagged = anomalies.detect(df)
    out = flagged[[
        "reference_number", "vendor_name_clean", "department_name_en", "contract_date",
        "contract_value", "original_value", "amendment_value", *anomalies.FLAG_COLUMNS,
        "flag_reasons",
    ]]
    con.register("flagged_df", out)
    con.execute("CREATE OR REPLACE TABLE anomaly_flags AS SELECT * FROM flagged_df")
    con.unregister("flagged_df")

    stats = {
        "contracts": con.execute("SELECT count(*) FROM stg_contracts").fetchone()[0],
        "flagged": len(out),
        "seconds": round(time.time() - t0, 1),
    }
    con.execute("CREATE OR REPLACE TABLE build_info AS SELECT ? AS source_file, now() AS built_at",
                [csv_path.name])
    con.close()
    tmp.replace(db_path)
    # Search index, saved next to the database so the app doesn't rebuild it at start-up.
    with duckdb.connect(str(db_path), read_only=True) as ro:
        retrieval.build_index(ro, db_path)
    stats["seconds"] = round(time.time() - t0, 1)
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", type=Path, default=SAMPLE_CSV,
                    help="open.canada.ca contracts CSV (default: committed synthetic sample)")
    ap.add_argument("--db", type=Path, default=DB_PATH)
    args = ap.parse_args()
    stats = build(args.csv, args.db)
    print(f"Built {args.db}: {stats['contracts']:,} contracts, "
          f"{stats['flagged']:,} flagged, {stats['seconds']}s")


if __name__ == "__main__":
    main()
