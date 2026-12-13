import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DB_PATH = Path(os.getenv("SB_DB_PATH", ROOT / "data" / "shadow_budget.duckdb"))
SAMPLE_CSV = ROOT / "sample_data" / "contracts_sample.csv.gz"

# Agent settings. Model and effort are env vars so the deploy can change them
# without a code change.
AGENT_MODEL = os.getenv("SB_MODEL", "claude-opus-5-5")
AGENT_EFFORT = os.getenv("SB_EFFORT", "medium")
JUDGE_MODEL = os.getenv("SB_JUDGE_MODEL", "claude-opus-5-5")
MAX_AGENT_STEPS = int(os.getenv("SB_MAX_STEPS", "8"))

# Public-demo guard rails (the deploy pays for every question)
RATE_LIMIT_PER_IP_PER_HOUR = int(os.getenv("SB_RATE_LIMIT_PER_HOUR", "20"))
DAILY_QUESTION_CAP = int(os.getenv("SB_DAILY_CAP", "300"))
