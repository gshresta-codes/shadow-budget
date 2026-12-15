FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    SB_DB_PATH=/app/data/shadow_budget.duckdb PORT=8000

WORKDIR /app
COPY requirements-agent.txt .
RUN pip install -r requirements-agent.txt

COPY shadow_budget/ shadow_budget/
COPY sample_data/ sample_data/
COPY evals/ evals/
COPY docker/entrypoint.sh /entrypoint.sh

# Run as a non-root user; data/ must be writable for the start-up build/download.
RUN useradd --create-home --uid 1000 app && mkdir -p /app/data && chown -R app /app
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
  CMD python -c "import urllib.request,os; urllib.request.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/healthz')"
ENTRYPOINT ["/entrypoint.sh"]
