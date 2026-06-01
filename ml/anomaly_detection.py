import pandas as pd
import numpy as np
from sqlalchemy import create_engine, text, Text, Float
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from dotenv import load_dotenv
from pathlib import Path
import os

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

def add_statistical_flags(df):
    """Rule-based anomaly flagging"""
    print("Applying statistical flags...")
    
    df['flag_high_value'] = 0
    df['flag_high_amendment'] = 0
    df['flag_negative_value'] = 0
    df['flag_single_bid'] = 0
    df['flag_reasons'] = ''

    # Flag 1: Contract value > mean + 3 std within department
    dept_stats = df.groupby('department_name_en')['contract_value'].agg(['mean', 'std']).reset_index()
    dept_stats.columns = ['department_name_en', 'dept_mean', 'dept_std']
    df = df.merge(dept_stats, on='department_name_en', how='left')
    df['flag_high_value'] = (
        df['contract_value'] > df['dept_mean'] + 3 * df['dept_std']
    ).astype(int)

    # Flag 2: Amendment value > 50% of original contract value
    df['flag_high_amendment'] = (
        (df['amendment_value'] > 0) &
        (df['original_value'] > 0) &
        (df['amendment_value'] / df['original_value'] > 0.5)
    ).astype(int)

    # Flag 3: Negative contract values
    df['flag_negative_value'] = (df['contract_value'] < 0).astype(int)

    # Flag 4: Single bid contracts over $100k
    df['flag_single_bid'] = (
        (df['number_of_bids'] == 1) &
        (df['contract_value'] > 100000)
    ).astype(int)

    # Build reason string
    df.loc[df['flag_high_value'] == 1, 'flag_reasons'] += 'Unusually high value; '
    df.loc[df['flag_high_amendment'] == 1, 'flag_reasons'] += 'High amendment ratio; '
    df.loc[df['flag_negative_value'] == 1, 'flag_reasons'] += 'Negative contract value; '
    df.loc[df['flag_single_bid'] == 1, 'flag_reasons'] += 'Single bid over $100k; '

    df['flag_reasons'] = df['flag_reasons'].str.strip('; ')

    return df

def run_isolation_forest(df):
    """ML-based anomaly detection"""
    print("Running Isolation Forest...")

    features = ['contract_value', 'amendment_value', 'value_increase', 'contract_duration_days']
    
    # Only use rows where all features are available
    ml_df = df[features].copy()
    ml_df = ml_df.fillna(0)
    ml_df = ml_df.replace([np.inf, -np.inf], 0)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(ml_df)

    model = IsolationForest(contamination=0.05, random_state=42, n_jobs=-1)
    df['isolation_forest_flag'] = model.fit_predict(X_scaled)
    df['is_ml_anomaly'] = (df['isolation_forest_flag'] == -1).astype(int)

    print(f"Isolation Forest flagged {df['is_ml_anomaly'].sum():,} anomalies")
    return df

def save_anomalies(df):
    """Save flagged contracts to database"""
    print("Saving anomaly flags to database...")

    # Any contract flagged by at least one method
    anomalies = df[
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

    anomalies[output_cols].to_sql(
        'anomaly_flags',
        engine,
        if_exists='replace',
        index=False,
        dtype={'flag_reasons': Text, 'vendor_name_clean': Text,
               'department_name_en': Text, 'reference_number': Text}
    )

    print(f"Saved {len(anomalies):,} flagged contracts to anomaly_flags table")
    return anomalies

if __name__ == "__main__":
    df = load_data()
    df = add_statistical_flags(df)
    df = run_isolation_forest(df)
    anomalies = save_anomalies(df)

    print("\n--- Anomaly Summary ---")
    print(f"Total contracts analyzed:        {len(df):,}")
    print(f"High value flags:                {df['flag_high_value'].sum():,}")
    print(f"High amendment flags:            {df['flag_high_amendment'].sum():,}")
    print(f"Negative value flags:            {df['flag_negative_value'].sum():,}")
    print(f"Single bid flags:                {df['flag_single_bid'].sum():,}")
    print(f"Isolation Forest flags:          {df['is_ml_anomaly'].sum():,}")
    print(f"Total unique flagged contracts:  {len(anomalies):,}")