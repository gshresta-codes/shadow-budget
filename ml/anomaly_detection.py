import pandas as pd
from sqlalchemy import create_engine, Text
from dotenv import load_dotenv
from pathlib import Path
import os
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from shadow_budget import anomalies  # noqa: E402

load_dotenv(dotenv_path=Path(__file__).resolve().parent.parent / ".env")

engine = create_engine(
    f"mysql+pymysql://{os.getenv('DB_USER')}:{os.getenv('DB_PASSWORD')}@"
    f"{os.getenv('DB_HOST')}:{os.getenv('DB_PORT')}/{os.getenv('DB_NAME')}"
)

def load_data():
    print("Loading data from database...")
    query = """
        SELECT 
            reference_number,
            vendor_name_clean,
            department_name_en,
            contract_date,
            contract_value,
            original_value,
            amendment_value,
            value_increase,
            has_amendment,
            contract_duration_days,
            number_of_bids,
            solicitation_procedure,
            reporting_period
        FROM shadow_budget.stg_contracts
    """
    df = pd.read_sql(query, engine)
    print(f"Loaded {len(df):,} contracts")
    return df

# Detection logic lives in shadow_budget/anomalies.py so the MySQL path here
# and the DuckDB build used by the agent flag exactly the same contracts.
def add_statistical_flags(df):
    print("Applying statistical flags...")
    return anomalies.add_statistical_flags(df)


def run_isolation_forest(df):
    print("Running Isolation Forest...")
    df = anomalies.build_reasons(anomalies.run_isolation_forest(df))
    print(f"Isolation Forest flagged {df['is_ml_anomaly'].sum():,} anomalies")
    return df

def save_anomalies(df):
    """Save flagged contracts to database"""
    print("Saving anomaly flags to database...")

    # Any contract flagged by at least one method
    flagged = df[
        (df['flag_high_value'] == 1) |
        (df['flag_high_amendment'] == 1) |
        (df['flag_negative_value'] == 1) |
        (df['flag_single_bid'] == 1) |
        (df['is_ml_anomaly'] == 1)
    ].copy()

    output_cols = [
        'reference_number', 'vendor_name_clean', 'department_name_en',
        'contract_date', 'contract_value', 'original_value', 'amendment_value',
        'flag_high_value', 'flag_high_amendment', 'flag_negative_value',
        'flag_single_bid', 'is_ml_anomaly', 'flag_reasons'
    ]

    flagged[output_cols].to_sql(
        'anomaly_flags',
        engine,
        if_exists='replace',
        index=False,
        dtype={'flag_reasons': Text, 'vendor_name_clean': Text,
               'department_name_en': Text, 'reference_number': Text}
    )

    print(f"Saved {len(flagged):,} flagged contracts to anomaly_flags table")
    return flagged

if __name__ == "__main__":
    df = load_data()
    df = add_statistical_flags(df)
    df = run_isolation_forest(df)
    flagged = save_anomalies(df)

    print("\n--- Anomaly Summary ---")
    print(f"Total contracts analyzed:        {len(df):,}")
    print(f"High value flags:                {df['flag_high_value'].sum():,}")
    print(f"High amendment flags:            {df['flag_high_amendment'].sum():,}")
    print(f"Negative value flags:            {df['flag_negative_value'].sum():,}")
    print(f"Single bid flags:                {df['flag_single_bid'].sum():,}")
    print(f"Isolation Forest flags:          {df['is_ml_anomaly'].sum():,}")
    print(f"Total unique flagged contracts:  {len(flagged):,}")