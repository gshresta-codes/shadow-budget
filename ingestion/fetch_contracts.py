import pandas as pd
from sqlalchemy import create_engine, text, Text, Float, DateTime
from dotenv import load_dotenv
import os

# Load environment variables
load_dotenv()

# Database connection
DB_USER = os.getenv("DB_USER")
DB_PASSWORD = os.getenv("DB_PASSWORD")
DB_HOST = os.getenv("DB_HOST")
DB_PORT = os.getenv("DB_PORT")
DB_NAME = os.getenv("DB_NAME")

# MySQL connection string
engine = create_engine(
    f"mysql+pymysql://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}"
)

# Columns to keep
KEEP_COLUMNS = [
    "reference_number", "vendor_name", "vendor_postal_code", "buyer_name",
    "contract_date", "description_en", "contract_period_start", "delivery_date",
    "contract_value", "original_value", "amendment_value", "solicitation_procedure",
    "limited_tendering_reason", "number_of_bids", "award_criteria",
    "owner_org_title", "country_of_vendor", "instrument_type", "reporting_period"
]

def clean_dataframe(df):
    """Clean and filter the raw dataframe"""
    
    # Keep only columns we need (only keep if they exist in the file)
    cols_to_keep = [c for c in KEEP_COLUMNS if c in df.columns]
    df = df[cols_to_keep]
    
    # Remove rows where contract_value is 0 or null
    df = df[df["contract_value"].notna()]
    df = df[df["contract_value"] != 0]
    
    # Fill missing amendment values with 0
    if "amendment_value" in df.columns:
        df["amendment_value"] = df["amendment_value"].fillna(0)
    
    # Fill missing original_value with contract_value
    if "original_value" in df.columns:
        df["original_value"] = df["original_value"].fillna(df["contract_value"])
    
    # Parse dates
    for date_col in ["contract_date", "contract_period_start", "delivery_date"]:
        if date_col in df.columns:
            df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    
    # Clean contract_value — remove any $ signs or commas if present
    df["contract_value"] = pd.to_numeric(
        df["contract_value"].astype(str).str.replace("[$,]", "", regex=True),
        errors="coerce"
    )
    
    # Drop rows with missing vendor or date
    df = df.dropna(subset=["vendor_name", "contract_date"])
    
    # Strip whitespace from string columns
    str_cols = df.select_dtypes(include="object").columns
    df[str_cols] = df[str_cols].apply(lambda x: x.str.strip())
    
    return df

COLUMN_TYPES = {
    "reference_number": Text,
    "vendor_name": Text,
    "vendor_postal_code": Text,
    "buyer_name": Text,
    "description_en": Text,
    "solicitation_procedure": Text,
    "limited_tendering_reason": Text,
    "award_criteria": Text,
    "owner_org_title": Text,
    "country_of_vendor": Text,
    "instrument_type": Text,
    "reporting_period": Text,
}

def load_csv_to_db(filepath):
    """Load CSV in chunks to handle large files"""
    
    print(f"Loading file: {filepath}")
    
    chunk_size = 10000
    total_rows = 0
    first_chunk = True
    
    for chunk in pd.read_csv(filepath, chunksize=chunk_size, low_memory=False):
        
        # Clean the chunk
        chunk = clean_dataframe(chunk)
        
        if len(chunk) == 0:
            continue
        
        # Write to database
        # First chunk creates the table, subsequent chunks append
        if first_chunk:
            chunk.to_sql(
                "raw_contracts",
                engine,
                if_exists="replace",
                index=False,
                dtype=COLUMN_TYPES
            )
            first_chunk = False
        else:
            chunk.to_sql(
                "raw_contracts",
                engine,
                if_exists="append",
                index=False,
                dtype=COLUMN_TYPES
            )
        
        total_rows += len(chunk)
        print(f"  Loaded {total_rows} rows so far...")
    
    print(f"Done! Total rows loaded: {total_rows}")

def verify_load():
    """Quick check to confirm data loaded correctly"""
    with engine.connect() as conn:
        result = conn.execute(text("SELECT COUNT(*) FROM raw_contracts"))
        count = result.fetchone()[0]
        print(f"\nVerification: {count} rows in raw_contracts table")
        
        result = conn.execute(text("""
            SELECT MIN(contract_value), MAX(contract_value), AVG(contract_value)
            FROM raw_contracts
        """))
        stats = result.fetchone()
        print(f"Contract value — Min: ${stats[0]:,.2f} | Max: ${stats[1]:,.2f} | Avg: ${stats[2]:,.2f}")

if __name__ == "__main__":
    # Update this path to wherever you saved the CSV
    CSV_PATH = "data/contracts.csv"
    
    load_csv_to_db(CSV_PATH)
    verify_load()