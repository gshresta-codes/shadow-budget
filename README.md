# Shadow Budget 🏛️

An end-to-end data engineering and machine learning project that ingests, transforms, 
and analyzes 1.27 million rows of open procurement data to surface anomalous spending 
patterns through automated detection and an interactive dashboard.

## Ask it questions (agent + MCP server)
Shadow Budget now has a Claude agent and a public MCP server on top of the pipeline:
six read-only tools (search, contract lookup, vendor and department profiles,
anomalies), a 200-case retrieval and faithfulness eval, Docker and CI.
See [docs/AGENT.md](docs/AGENT.md).

```bash
pip install -r requirements-dev.txt
python -m shadow_budget.build_db            # synthetic sample, or --csv data/contracts.csv
uvicorn shadow_budget.api:app               # http://localhost:8000
python evals/run_eval.py tools              # 200 cases, no API key needed
```

## Agent evaluation: Claude vs an open-weight model
The agent was evaluated with **Claude (Haiku 5.5 and Opus 5.5)** and with the open-weight
**gpt-oss-120b** (via Groq's free tier) to compare results. Both use the same
questions, system prompt, six tools, step limit and scoring. The eval runs against the
synthetic 3,000-contract sample database in `sample_data/`, so anyone can reproduce it
without the full dataset. Scoring is deterministic: no LLM judge was used.

**Claude Haiku 5.5, all 200 cases** (cost $0.14, median 2.4 s per question)

| Category | Cases | Retrieval | Correct | Cited | Number faithfulness |
|---|---|---|---|---|---|
| Contract lookup | 35 | 100% | 100% | 100% | 99.3% |
| Anomaly explanation | 30 | 100% | 100% | 100% | 88.6% |
| Vendor total | 30 | 100% | 100% | – | 99.3% |
| Department spend by year | 30 | 100% | 100% | – | 100% |
| Search | 45 | 100% | 100% | – | 93.8% |
| Unanswerable (should decline) | 30 | – | 100% | – | 100% |
| **All** | **200** | **100%** | **100%** | **100%** | **96.7%** |

**Head to head on the same 24 cases** (4 per category; the free tier's daily limit rules out a full 200-case run)

| Model | Correct | Cited | Number faithfulness | Median latency | Cost |
|---|---|---|---|---|---|
| Claude Opus 5.5 | 100% | 100% | 95.2% | 5.5 s | $0.78 |
| Claude Haiku 5.5 | 100% | 100% | 95.1% | 2.6 s | $0.02 |
| gpt-oss-120b (Groq free tier) | 100% | 100% | 95.5% | 13.6 s* | $0 |

\* Includes waits for the free tier's rate limits.

All three models answered every question correctly. The difference is in speed and cost:
Haiku matched Opus at about 1/40th of the cost and twice the speed. Opus wrote the most
detailed answers (averages, durations, per-department breakdowns), and those worked-out
figures are what keep its number faithfulness below 100%.

How to read the metrics:
- **Correct:** the answer has the right amount, vendor or flag reason. For search, it found
  and cited a relevant contract (amounts are not checked here; number faithfulness covers
  them). For unanswerable questions, it declined without inventing a figure.
- **Number faithfulness:** the share of amounts (100 or more) in the answer that appear in
  a tool result. Figures the model works out itself, such as "138% above the original",
  count against it, and so do real mistakes. For example, gpt-oss-120b once reported a
  $83,086.99 contract as "$83.1M".

Reproduce the runs (details and options in [docs/AGENT.md](docs/AGENT.md)):
```bash
SB_PROVIDER=anthropic SB_MODEL=claude-haiku-5-5 python evals/run_eval.py agent   # needs ANTHROPIC_API_KEY
SB_PROVIDER=openai_compat python evals/run_eval.py agent --per-category 4       # needs SB_OPENAI_API_KEY (Groq)
```

## The Problem
Large-scale procurement datasets are publicly available but nearly impossible to interpret 
at scale. Manual analysis of millions of contracts is slow, inconsistent, and misses 
patterns that only emerge across the full dataset. This project automates that process.

## What This Does
- Ingests 1.27M+ contract records from an open government data API into a MySQL database
- Transforms raw data into clean, analysis-ready models using dbt
- Detects anomalous contracts using both rule-based statistical flagging and Isolation Forest ML
- Surfaces findings through an interactive multi-page Streamlit dashboard

## Key Findings
- Analyzed **1,274,009 contracts** worth hundreds of billions in total spend
- Flagged **162,054 anomalous contracts** (12.7% of all contracts) across 5 detection methods
- Identified **97,683 contracts** amended by more than 50% of their original value
- Found **44,030 single-bid contracts** worth over $100,000 each
- Detected **177 contracts** with negative values indicating unusual credit adjustments

## Tech Stack

| Layer | Tool |
|---|---|
| Language | Python, SQL |
| Data Ingestion | Python (Pandas, SQLAlchemy, PyMySQL) |
| Storage | MySQL |
| Transformation | dbt (staging + marts models) |
| ML / Anomaly Detection | Scikit-learn (Isolation Forest, StandardScaler) |
| Dashboard | Streamlit + Plotly |
| Environment | python-dotenv, virtual environment |

## Project Structure
shadow-budget/
├── data/                          # Raw data files (not committed)
├── ingestion/
│   └── fetch_contracts.py         # Data ingestion pipeline
├── dbt_project/
│   └── models/
│       ├── staging/               # stg_contracts.sql
│       └── marts/                 # mart_vendor_summary.sql
├── ml/
│   └── anomaly_detection.py       # Statistical + ML anomaly detection
├── dashboard/
│   └── app.py                     # Streamlit dashboard
├── .env                           # Local credentials (not committed)
├── .gitignore
└── README.md

## Anomaly Detection Methods

**Rule-based flags:**
- High value: contract value > mean + 3 standard deviations within department
- High amendment: amendment value > 50% of original contract value  
- Negative value: contracts with negative dollar amounts
- Single bid: sole-source contracts over $100,000

**ML-based:**
- Isolation Forest on 4 numeric features with 5% contamination rate
- Features: contract value, amendment value, value increase, contract duration

## How to Run

### Prerequisites
- Python 3.10+
- MySQL 8.0+
- Git

### Setup
```bash
# Clone the repo
git clone https://github.com/gshresta-codes/shadow-budget.git
cd shadow-budget

# Create virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # Mac/Linux

# Install dependencies
pip install -r requirements.txt
```

### Configure environment
Create a `.env` file in the root:
DB_USER=your_mysql_user
DB_PASSWORD=your_password
DB_HOST=localhost
DB_PORT=3306
DB_NAME=shadow_budget

### Run the pipeline
```bash
# 1. Ingest data
python ingestion/fetch_contracts.py

# 2. Run dbt transformations
cd dbt_project
dbt run
cd ..

# 3. Run anomaly detection
python ml/anomaly_detection.py

# 4. Launch dashboard
streamlit run dashboard/app.py
```

## Dashboard Pages
- **Overview** — total spend trends, top departments by spend over time
- **Anomaly Explorer** — filterable table of flagged contracts with detection reasons
- **Vendor Intelligence** — vendor concentration, amendment rates, multi-department presence

## Data Source
Open government procurement data available publicly at open.canada.ca