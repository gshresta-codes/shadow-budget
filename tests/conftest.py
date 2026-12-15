import os
from pathlib import Path

import pytest

# Build the test database from the committed synthetic sample once per session,
# before any shadow_budget module reads SB_DB_PATH.
_DB = Path(os.environ.setdefault("SB_DB_PATH", "/tmp/shadow_budget_test.duckdb"))
# Pin the provider so a developer's shell env cannot change the default-path tests.
os.environ["SB_PROVIDER"] = "anthropic"


@pytest.fixture(scope="session", autouse=True)
def sample_db():
    from shadow_budget import build_db, tools
    from shadow_budget.config import SAMPLE_CSV

    build_db.build(SAMPLE_CSV, _DB)
    tools.use_database(str(_DB))
    return _DB
