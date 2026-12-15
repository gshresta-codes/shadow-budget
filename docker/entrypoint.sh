#!/bin/sh
# Pick the database at start-up:
#   1. SB_DB_PATH already exists (mounted volume or baked in)  -> use it
#   2. SB_DB_URL is set  -> download the prebuilt DuckDB file (e.g. a GitHub release asset),
#                           and SB_DB_URL.index.joblib if it exists, else build the index here
#   3. otherwise         -> build from the committed synthetic sample (demo mode)
set -e
DB="${SB_DB_PATH:-/app/data/shadow_budget.duckdb}"
if [ ! -f "$DB" ]; then
  mkdir -p "$(dirname "$DB")"
  if [ -n "$SB_DB_URL" ]; then
    echo "Downloading database from SB_DB_URL..."
    python -c "import os, urllib.request; urllib.request.urlretrieve(os.environ['SB_DB_URL'], '$DB.part')"
    mv "$DB.part" "$DB"
    python -c "import os, urllib.request; urllib.request.urlretrieve(os.environ['SB_DB_URL'] + '.index.joblib', '$DB.index.joblib')" \
      || echo "No prebuilt index at SB_DB_URL.index.joblib; building it."
  else
    echo "No database found; building from the synthetic sample (demo mode)."
    python -m shadow_budget.build_db --db "$DB"
  fi
fi
if [ ! -f "$DB.index.joblib" ]; then
  python -c "import duckdb; from shadow_budget import retrieval; retrieval.build_index(duckdb.connect('$DB', read_only=True), '$DB')"
fi
exec uvicorn shadow_budget.api:app --host 0.0.0.0 --port "${PORT:-8000}" --proxy-headers --forwarded-allow-ips='*'
