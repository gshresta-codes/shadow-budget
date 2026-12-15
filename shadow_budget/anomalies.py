"""Anomaly detection shared by the MySQL script (ml/anomaly_detection.py) and
the DuckDB build (shadow_budget/build_db.py). Pure pandas in, pandas out: no
database code here, so it can be unit tested.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

ML_FEATURES = ["contract_value", "amendment_value", "value_increase", "contract_duration_days"]

FLAG_COLUMNS = [
    "flag_high_value",
    "flag_high_amendment",
    "flag_negative_value",
    "flag_single_bid",
    "is_ml_anomaly",
]

REASON_TEXT = {
    "flag_high_value": "Unusually high value for its department (> mean + 3 std)",
    "flag_high_amendment": "Amended by more than 50% of original value",
    "flag_negative_value": "Negative contract value",
    "flag_single_bid": "Single bid over $100k",
    "is_ml_anomaly": "Isolation Forest outlier",
}


def add_statistical_flags(df: pd.DataFrame) -> pd.DataFrame:
    """Rule-based flags. Same rules as the original script."""
    df = df.copy()
    for col in ("contract_value", "original_value", "amendment_value"):
        df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)
    df["number_of_bids"] = pd.to_numeric(df["number_of_bids"], errors="coerce")

    stats = df.groupby("department_name_en")["contract_value"].agg(["mean", "std"])
    stats.columns = ["dept_mean", "dept_std"]
    df = df.join(stats, on="department_name_en")

    df["flag_high_value"] = (df["contract_value"] > df["dept_mean"] + 3 * df["dept_std"]).astype(int)
    df["flag_high_amendment"] = (
        (df["amendment_value"] > 0)
        & (df["original_value"] > 0)
        & (df["amendment_value"] / df["original_value"] > 0.5)
    ).astype(int)
    df["flag_negative_value"] = (df["contract_value"] < 0).astype(int)
    df["flag_single_bid"] = ((df["number_of_bids"] == 1) & (df["contract_value"] > 100_000)).astype(int)
    return df.drop(columns=["dept_mean", "dept_std"])


def run_isolation_forest(df: pd.DataFrame, contamination: float = 0.05, seed: int = 42) -> pd.DataFrame:
    df = df.copy()
    X = df[ML_FEATURES].apply(pd.to_numeric, errors="coerce").astype(float)
    X = X.replace([np.inf, -np.inf], np.nan).fillna(0)
    X_scaled = StandardScaler().fit_transform(X)
    model = IsolationForest(contamination=contamination, random_state=seed, n_jobs=-1)
    df["is_ml_anomaly"] = (model.fit_predict(X_scaled) == -1).astype(int)
    return df


def build_reasons(df: pd.DataFrame) -> pd.DataFrame:
    """Human-readable reasons. Unlike the original script, ML flags get a
    reason too, so the agent can explain every flagged contract."""
    df = df.copy()
    parts = [np.where(df[c] == 1, REASON_TEXT[c] + "; ", "") for c in FLAG_COLUMNS]
    joined = parts[0]
    for p in parts[1:]:
        joined = np.char.add(joined.astype(str), p.astype(str))
    df["flag_reasons"] = pd.Series(joined, index=df.index).str.rstrip("; ")
    return df


def detect(df: pd.DataFrame) -> pd.DataFrame:
    """Run every detector and return only flagged rows."""
    df = build_reasons(run_isolation_forest(add_statistical_flags(df)))
    return df[df[FLAG_COLUMNS].sum(axis=1) > 0].copy()
