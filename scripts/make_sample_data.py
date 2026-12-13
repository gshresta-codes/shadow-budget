"""Generate a small SYNTHETIC contracts CSV with the same columns as the
open.canada.ca proactive-disclosure contracts file.

Why: CI, tests and the eval set need data that is committed to the repo and
identical on every machine. The real 1.27M-row file is too big to commit and
is downloaded separately (see docs/AGENT.md). Every value here is made up.

Usage:
    python scripts/make_sample_data.py --rows 3000 --out sample_data/contracts_sample.csv.gz
"""
from __future__ import annotations

import argparse
import random
from datetime import date, timedelta

import numpy as np
import pandas as pd

DEPARTMENTS = [
    ("Department of National Defence", "Ministère de la Défense nationale"),
    ("Public Services and Procurement Canada", "Services publics et Approvisionnement Canada"),
    ("Health Canada", "Santé Canada"),
    ("Shared Services Canada", "Services partagés Canada"),
    ("Transport Canada", "Transports Canada"),
    ("Environment and Climate Change Canada", "Environnement et Changement climatique Canada"),
    ("Employment and Social Development Canada", "Emploi et Développement social Canada"),
    ("Royal Canadian Mounted Police", "Gendarmerie royale du Canada"),
    ("Fisheries and Oceans Canada", "Pêches et Océans Canada"),
    ("Statistics Canada", "Statistique Canada"),
]

VENDOR_STEMS = [
    "Northwind", "Maple Ridge", "Boreal", "Aurora", "Laurentian", "Prairie",
    "Cascadia", "Tundra", "Granite", "Harbourview", "Red River", "Kestrel",
    "Summit", "Bluewater", "Ironwood", "Cedar", "Polaris", "Fundy", "Algonquin",
    "Chinook", "Muskoka", "Superior", "Okanagan", "Rideau", "Niagara",
]
VENDOR_SUFFIX = [
    "Consulting Inc.", "Technologies Ltd.", "Solutions Corp.", "Group Inc.",
    "Systems Ltd.", "Logistics Inc.", "Engineering Ltd.", "Analytics Inc.",
]

# (category, description templates) – {x} is filled from the extras list
CATEGORIES = {
    "it": (["Cloud hosting services for {x}", "Software licence renewal for {x}",
            "Cybersecurity assessment of {x}", "Help desk support for {x}",
            "Network equipment for {x}"],
           ["case management system", "payroll platform", "data centre migration",
            "border systems", "email infrastructure", "geospatial portal"]),
    "consulting": (["Management consulting on {x}", "Program evaluation of {x}",
                    "Change management support for {x}", "Audit services for {x}"],
                   ["procurement reform", "workforce planning", "fleet modernization",
                    "benefits delivery", "climate adaptation strategy"]),
    "defence": (["Maintenance of {x}", "Spare parts for {x}", "Training simulator for {x}",
                 "Ammunition supply for {x}"],
                ["CH-148 Cyclone helicopters", "Halifax-class frigates",
                 "light armoured vehicles", "Arctic patrol vessels", "CF-18 fleet"]),
    "facilities": (["Janitorial services at {x}", "Roof repair at {x}",
                    "HVAC upgrade at {x}", "Snow removal at {x}", "Security guard services at {x}"],
                   ["Ottawa headquarters", "Gatineau campus", "Vancouver regional office",
                    "Halifax laboratory", "Winnipeg warehouse"]),
    "research": (["Laboratory supplies for {x}", "Field survey of {x}",
                  "Scientific instruments for {x}", "Data collection for {x}"],
                 ["Atlantic salmon stocks", "air quality monitoring", "wastewater surveillance",
                  "Great Lakes water levels", "the census pilot"]),
}

SOLICITATION = ["TC", "TN", "OB", "AC", "ST"]  # competitive / non-competitive codes (illustrative)
INSTRUMENTS = ["C", "A", "SOSA"]


def make_rows(n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rnd = random.Random(seed)
    vendors = [f"{s} {suf}" for s in VENDOR_STEMS for suf in rnd.sample(VENDOR_SUFFIX, 2)]
    # A few vendors get most of the work, like real procurement data
    vendor_weights = rng.pareto(1.2, len(vendors)) + 0.05
    vendor_weights /= vendor_weights.sum()

    rows = []
    start = date(2016, 1, 1)
    for i in range(n):
        dept_en, dept_fr = DEPARTMENTS[rng.integers(len(DEPARTMENTS))]
        cat = rnd.choice(list(CATEGORIES))
        templates, extras = CATEGORIES[cat]
        desc = rnd.choice(templates).format(x=rnd.choice(extras))
        vendor = vendors[rng.choice(len(vendors), p=vendor_weights)]
        # messy casing / whitespace so the staging model's UPPER(TRIM()) matters
        if rng.random() < 0.15:
            vendor = "  " + vendor.lower() + " "

        c_date = start + timedelta(days=int(rng.integers(0, 365 * 9)))
        period_start = c_date + timedelta(days=int(rng.integers(0, 60)))
        delivery = period_start + timedelta(days=int(rng.integers(30, 1100)))

        original = float(np.round(rng.lognormal(10.5, 1.4), 2))
        amendment = 0.0
        if rng.random() < 0.25:
            amendment = float(np.round(original * rng.uniform(0.05, 1.5), 2))
        value = original + amendment
        if rng.random() < 0.003:  # credit adjustments
            value = -float(np.round(rng.uniform(1_000, 50_000), 2))
        if rng.random() < 0.004:  # a handful of very large contracts
            value *= rng.uniform(40, 120)
            original = value - amendment

        bids = int(rng.choice([1, 1, 2, 3, 4, 5, 6, 8]))
        rows.append({
            "reference_number": f"SB-{c_date.year}-{i:06d}",
            "vendor_name": vendor,
            "vendor_postal_code": f"K{rng.integers(1, 9)}{chr(65 + rng.integers(0, 26))}",
            "buyer_name": f"Buyer {rng.integers(1, 200):03d}",
            "contract_date": c_date.isoformat(),
            "description_en": desc,
            "contract_period_start": period_start.isoformat(),
            "delivery_date": delivery.isoformat(),
            "contract_value": round(value, 2),
            "original_value": round(original, 2),
            "amendment_value": round(amendment, 2) if amendment else None,
            "solicitation_procedure": rnd.choice(SOLICITATION),
            "limited_tendering_reason": None if bids > 1 else "05",
            "number_of_bids": bids,
            "award_criteria": rnd.choice(["Lowest price", "Best value", None]),
            "owner_org_title": f"{dept_en} | {dept_fr}",
            "country_of_vendor": "CA" if rng.random() < 0.92 else rnd.choice(["US", "GB", "FR"]),
            "instrument_type": rnd.choice(INSTRUMENTS),
            "reporting_period": f"{c_date.year}-{c_date.year + 1}-Q{(c_date.month - 1) // 3 + 1}",
        })
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="sample_data/contracts_sample.csv.gz")
    args = ap.parse_args()
    df = make_rows(args.rows, args.seed)
    df.to_csv(args.out, index=False)
    print(f"Wrote {len(df):,} synthetic rows to {args.out}")


if __name__ == "__main__":
    main()
