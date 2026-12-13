# Shadow Budget agent

A Claude agent and a public MCP server on top of the Shadow Budget pipeline.
Ask a question in plain English ("Which single-bid contracts over $1M did
Transport Canada award in 2023?") and the agent answers with tool calls over the
1.27M contracts and anomaly flags, citing contract reference numbers.

```
open.canada.ca CSV ──► build_db.py ──► shadow_budget.duckdb + search index
                       (same cleaning, dbt models    │
                        and anomaly rules as the     ▼
                        MySQL pipeline)          tools.py  (6 read-only tools)
                                                  │      │
                                     mcp_server.py      agent.py (Claude, tool-use loop)
                                     (stdio + /mcp)          │
                                                  api.py: chat page, /api/ask, /mcp
```

## Tools

| Tool | What it answers |
|---|---|
| `dataset_overview` | Scope: contract count, spend, date range, flag counts |
| `search_contracts` | "Find contracts about X", with department / vendor / year / value filters (TF-IDF retrieval; filters apply before ranking) |
| `get_contract` | One contract by reference number, with its anomaly flags and reasons |
| `vendor_profile` | A vendor's totals, amendment rate, departments, largest contracts (fuzzy name match) |
| `department_spend` | A department's spend by year and top vendors (fuzzy name match) |
| `list_anomalies` | Flagged contracts by flag type, department or vendor |

Every tool returns JSON with the reference numbers it used, so answers can be
checked against sources.

## Run it locally

```bash
pip install -r requirements-dev.txt

# Demo data: 3,000 synthetic contracts committed in sample_data/
python -m shadow_budget.build_db
# Real data: download the contracts CSV from open.canada.ca to data/contracts.csv, then
python -m shadow_budget.build_db --csv data/contracts.csv      # ~1 min, ~4.5 GB RAM peak

export ANTHROPIC_API_KEY=...        # or: ant auth login
python -m shadow_budget.agent "Who are Health Canada's top vendors?"
uvicorn shadow_budget.api:app --reload    # http://localhost:8000
```

Use the MCP server from Claude Desktop or Claude Code:

```json
{ "mcpServers": { "shadow-budget": {
    "command": "python", "args": ["-m", "shadow_budget.mcp_server"],
    "cwd": "/path/to/shadow-budget" } } }
```

or point any MCP client at the deploy's `https://<host>/mcp/`.

## Evals

`evals/cases.jsonl` has 200 cases generated from the database by
`evals/generate_cases.py`, with ground truth computed in SQL:

| Category | n | Checks |
|---|---|---|
| contract_lookup | 35 | value and vendor of a contract |
| anomaly_explain | 30 | every reason the contract was flagged |
| vendor_total | 30 | total spend and contract count |
| department_year | 30 | department spend in a year |
| search | 45 | the right contracts are retrieved (recall@10, MRR) |
| unanswerable | 30 | fake vendors, fake references, years with no data: the agent must say so |

```bash
python evals/run_eval.py tools                 # free, deterministic, runs in CI
python evals/run_eval.py agent --limit 20      # calls Claude
python evals/run_eval.py agent --judge         # all 200 + LLM faithfulness judge
```

Agent metrics: `retrieval_hit` (the gold contract/entity came back from a tool),
`answer_correct` (gold numbers within 1% and names in the answer, or a correct
"not in the data"), `citation_ok`, `numeric_faithfulness` (share of numbers in
the answer that some tool returned: catches invented figures without an LLM),
and `judge_faithful` (an LLM judge lists unsupported claims).

Re-generate the cases after building the real database:
`python evals/generate_cases.py --db data/shadow_budget.duckdb`.

## Scale (1.27M rows, measured on synthetic data of the same size)

| | |
|---|---|
| Build (CSV → DuckDB + flags + index) | ~50 s, ~4.5 GB peak RAM (run on a laptop, not the server) |
| DuckDB file / search index | ~100 MB / ~75 MB |
| Server memory | ~0.6 GB |
| Search latency (with or without filters) | 0.01–0.15 s |
| Tool-level eval, 200 cases | ~10 s |

## Deploy

The Docker image runs anywhere that runs containers. At start-up it uses, in order:
a database already at `SB_DB_PATH`, one downloaded from `SB_DB_URL` (for
example a GitHub release asset, plus `SB_DB_URL.index.joblib`), or one built
from the synthetic sample.

```bash
docker build -t shadow-budget .
docker run -p 8000:8000 -e ANTHROPIC_API_KEY=... shadow-budget
```

Environment variables: `ANTHROPIC_API_KEY` (without it the chat is off and the
tool routes and MCP still work), `SB_MODEL` (default `claude-opus-5-5`),
`SB_EFFORT` (default `medium`), `SB_RATE_LIMIT_PER_HOUR` (per IP, default 20),
`SB_DAILY_CAP` (default 300 questions/day).

Google Cloud Run (scales to zero, so it costs nothing while idle):

```bash
gcloud run deploy shadow-budget --source . --region northamerica-northeast2 \
  --memory 1Gi --allow-unauthenticated \
  --set-env-vars SB_DB_URL=https://github.com/<you>/shadow-budget/releases/download/data-v1/shadow_budget.duckdb \
  --set-secrets ANTHROPIC_API_KEY=anthropic-key:latest
```

## Design notes

- **DuckDB instead of MySQL for serving**: one file baked into or downloaded by
  the container, no database server to host. The MySQL/dbt/Streamlit pipeline is
  unchanged; `ml/anomaly_detection.py` now imports the shared detection code in
  `shadow_budget/anomalies.py` so both paths flag the same contracts.
- **Isolation Forest flags now have a reason** ("Isolation Forest outlier"), so
  the agent can explain every flagged contract.
- **Manual tool-use loop** rather than an SDK runner, so every call and output
  lands in a trace that the API returns and the eval scores.
- **Guard rails for a public demo**: read-only parameterised SQL, no free-form
  SQL tool, per-IP and daily question caps, flags framed as signals not findings.
