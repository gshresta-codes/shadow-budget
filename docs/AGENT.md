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
python evals/run_eval.py agent --limit 20      # calls Claude (or the free provider, see below)
python evals/run_eval.py agent --judge         # all 200 + LLM faithfulness judge
```

Agent metrics: `retrieval_hit` (the gold contract/entity came back from a tool),
`answer_correct` (gold numbers within 1% and names in the answer, or a correct
"not in the data"), `citation_ok`, `numeric_faithfulness` (share of numbers in
the answer that some tool returned: catches invented figures without an LLM),
and `judge_faithful` (an LLM judge lists unsupported claims).

Re-generate the cases after building the real database:
`python evals/generate_cases.py --db data/shadow_budget.duckdb`.

## Free provider (Groq / Gemini)

The agent and the agent-level eval can also run against a hosted
OpenAI-compatible chat-completions API, such as the Groq free tier with
`openai/gpt-oss-120b`. Dev iterations then cost nothing, and paid Claude runs are
kept for the final numbers. Both providers use the same system prompt, the same
six tools, the same step limit and the same trace shape, so their results files
can be compared directly. The default stays Anthropic: nothing changes unless
`SB_PROVIDER` is set. The web app (`/api/ask`) always uses Claude.

Groq (create a key in the Groq console; never commit it):

```bash
export SB_PROVIDER=openai_compat
export SB_OPENAI_API_KEY=...                                   # your Groq key
# optional, these are the defaults:
export SB_MODEL=openai/gpt-oss-120b
export SB_OPENAI_BASE_URL=https://api.groq.com/openai/v1

python -m shadow_budget.agent "Who are Health Canada's top vendors?"
python evals/run_eval.py agent --per-category 5               # 5 cases per category = 30 cases
```

Gemini uses the same variables with its OpenAI-compatible endpoint and a model you pick:

```bash
export SB_PROVIDER=openai_compat
export SB_OPENAI_API_KEY=...                                   # your Gemini API key
export SB_OPENAI_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/
export SB_MODEL=...                                            # a current Gemini Flash model
```

Paid Claude Haiku 5.5 run over all 200 cases (unset `SB_PROVIDER` or set it to `anthropic`):

```bash
export ANTHROPIC_API_KEY=...
SB_PROVIDER=anthropic SB_MODEL=claude-haiku-5-5 python evals/run_eval.py agent
# with the LLM judge (the judge defaults to claude-opus-5-5 for anthropic)
SB_PROVIDER=anthropic SB_MODEL=claude-haiku-5-5 python evals/run_eval.py agent --judge
```

Settings for the OpenAI-compatible provider, all optional except the key:

| Variable | Default | Meaning |
|---|---|---|
| `SB_PROVIDER` | `anthropic` | `anthropic` or `openai_compat` |
| `SB_MODEL` | `claude-opus-5-5`, or `openai/gpt-oss-120b` for `openai_compat` | agent model |
| `SB_OPENAI_BASE_URL` | `https://api.groq.com/openai/v1` | chat-completions base URL |
| `SB_OPENAI_API_KEY` | none (required for `openai_compat`) | API key, sent as a Bearer token |
| `SB_OPENAI_MAX_TOKENS` | `4096` | completion limit per request (Groq counts it against the per-minute token limit) |
| `SB_OPENAI_REASONING_EFFORT` | not sent | sent as `reasoning_effort` when set, e.g. `medium` |
| `SB_JUDGE_PROVIDER` | the value of `SB_PROVIDER` | provider for the `--judge` LLM judge |
| `SB_JUDGE_MODEL` | `claude-opus-5-5`, or the agent model when the judge is `openai_compat` (`openai/gpt-oss-120b` if the agent is Claude) | judge model |

The judge uses the same `SB_OPENAI_BASE_URL` and `SB_OPENAI_API_KEY`.

Selecting cases: `--per-category N` takes the first N cases of each category in
file order. It is applied after `--category` and before `--limit`, so
`--per-category 5` always picks the same 30 cases, and the same command can be
repeated on Claude.

Rate limits: free tiers limit requests and tokens per minute and per day, and
each case sends several requests that carry the tool schemas and tool outputs.
Expect tens of cases per day on the free tier, not all 200; check the current
limits in the provider's console.
- `--workers` defaults to 1 when the agent or the judge is `openai_compat`
  (4 when both are Anthropic), to stay under the per-minute limits.
- A 429 is retried, waiting for `Retry-After` or the "try again in Xs" hint
  (exponential backoff otherwise).
- A daily quota (requests or tokens per day), or a wait longer than two minutes,
  stops the run cleanly: no new cases start, the results so far are written and
  summarized, and the script prints `Stopped early: daily rate limit after <n> of <m> cases`.
  It exits 0 unless `--min-pass` fails. Runs are not resumed across days.
- An authentication failure (401/403) also stops the run, writes the partial
  results and exits non-zero.
- Any other error in a case (for example a 413 when one request is larger than the
  per-minute token limit) is recorded as a row with an `error` field and the run
  goes on. A judge error keeps the agent's answer and scores and sets `judge_error`.

Results files are named `evals/results/agent-<provider>-<model>-<YYYYmmdd-HHMMSS>.jsonl`
and `.md`, where every character of the model name outside `[A-Za-z0-9.-]` is
replaced by `_` (for example `agent-openai_compat-openai_gpt-oss-120b-<stamp>.jsonl`).
The markdown summary starts with the provider, model, judge, cases run, error
count, token totals and an estimated cost (`$0.00 (free tier assumed)` for
`openai_compat`). Tool-level files keep the `tools-<stamp>` name.

Comparing models:
- Use the same case selection for both models (the same `--per-category N`, or all 200).
- Use the same judge for both runs, preferably Claude, so `judge_faithful`
  measures the answers and not the judge. `numeric_faithfulness` needs no LLM and
  is the best faithfulness metric for free dev runs.
- Iterate on the free provider; keep paid Claude runs for the final numbers.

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

The provider variables (`SB_PROVIDER`, `SB_OPENAI_BASE_URL`, `SB_OPENAI_API_KEY`,
`SB_OPENAI_MAX_TOKENS`, `SB_OPENAI_REASONING_EFFORT`, `SB_JUDGE_PROVIDER`,
`SB_JUDGE_MODEL`) are optional and only affect the CLI agent and the eval; see
"Free provider (Groq / Gemini)". The default stays Anthropic, and the web app
always uses Claude (with `SB_MODEL` only when `SB_PROVIDER` is `anthropic`).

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
