"""Web app for the public deploy.

    uvicorn shadow_budget.api:app --host 0.0.0.0 --port 8000

Routes
  GET  /             chat page
  POST /api/ask      {"question": "..."} -> answer + tool trace (calls Claude)
  GET  /api/tools/*  the tools themselves, no LLM (handy for demos and debugging)
  POST /mcp/         remote MCP server (streamable HTTP, stateless)
  GET  /healthz      liveness + dataset size
"""
from __future__ import annotations

import os
import threading
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path

import anthropic
from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from shadow_budget import agent, tools
from shadow_budget.config import (
    AGENT_MODEL,
    AGENT_PROVIDER,
    DAILY_QUESTION_CAP,
    DEFAULT_MODELS,
    RATE_LIMIT_PER_IP_PER_HOUR,
)
from shadow_budget.mcp_server import server as mcp_server

STATIC = Path(__file__).parent / "static"

# The web app always uses Claude. SB_MODEL applies only when SB_PROVIDER is anthropic;
# otherwise it names a non-Claude model, so the default Claude model is used.
WEB_MODEL = AGENT_MODEL if AGENT_PROVIDER == "anthropic" else DEFAULT_MODELS["anthropic"]

mcp_app = mcp_server.streamable_http_app(
    streamable_http_path="/", stateless_http=True, json_response=True, host="0.0.0.0")


@asynccontextmanager
async def lifespan(_: FastAPI):
    # Build the search index before the first request, not during it.
    await run_in_threadpool(tools.search_contracts, "warm up", limit=1)
    async with mcp_server.session_manager.run():
        yield


app = FastAPI(title="Shadow Budget agent", lifespan=lifespan)
app.mount("/mcp", mcp_app)


# ------------------------------------------------------------ rate limiting
class _Limiter:
    """In-memory limits so a public demo can't run up the API bill.
    Per-process only: fine for one small instance."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.per_ip: dict[str, deque] = defaultdict(deque)
        self.day = time.strftime("%Y-%m-%d")
        self.day_count = 0

    def check(self, ip: str) -> None:
        now = time.time()
        with self.lock:
            today = time.strftime("%Y-%m-%d")
            if today != self.day:
                self.day, self.day_count = today, 0
            if self.day_count >= DAILY_QUESTION_CAP:
                raise HTTPException(429, "The demo's daily question limit is reached. Try tomorrow.")
            q = self.per_ip[ip]
            while q and now - q[0] > 3600:
                q.popleft()
            if len(q) >= RATE_LIMIT_PER_IP_PER_HOUR:
                raise HTTPException(429, "Too many questions from you this hour. Try again later.")
            q.append(now)
            self.day_count += 1


limiter = _Limiter()


def _client_ip(request: Request) -> str:
    fwd = request.headers.get("x-forwarded-for")
    return fwd.split(",")[0].strip() if fwd else (request.client.host if request.client else "?")


# ------------------------------------------------------------ routes
class AskIn(BaseModel):
    question: str = Field(min_length=3, max_length=500)


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")


@app.get("/healthz")
def healthz() -> dict:
    o = tools.dataset_overview()
    return {"ok": True, "contracts": o["contracts"], "source_file": o["source_file"],
            "llm_enabled": bool(os.getenv("ANTHROPIC_API_KEY"))}


@app.post("/api/ask")
async def ask(body: AskIn, request: Request) -> dict:
    if not os.getenv("ANTHROPIC_API_KEY"):
        raise HTTPException(503, "This deploy has no ANTHROPIC_API_KEY set; the tool routes still work.")
    limiter.check(_client_ip(request))
    try:
        # The web app is Anthropic-only, whatever SB_PROVIDER says (it checks ANTHROPIC_API_KEY above).
        result = await run_in_threadpool(agent.ask, body.question, model=WEB_MODEL, provider="anthropic")
    except anthropic.RateLimitError as e:
        raise HTTPException(429, "The model is busy. Try again in a minute.") from e
    except anthropic.APIStatusError as e:
        raise HTTPException(502, f"Model API error ({e.status_code}).") from e
    except anthropic.APIConnectionError as e:
        raise HTTPException(502, "Could not reach the model API.") from e
    return result.to_dict()


@app.get("/api/tools/overview")
def t_overview() -> dict:
    return tools.dataset_overview()


@app.get("/api/tools/search")
def t_search(q: str, department: str | None = None, vendor: str | None = None,
             year_from: int | None = None, year_to: int | None = None, limit: int = 10) -> dict:
    return tools.search_contracts(q, department, vendor, year_from, year_to, None, limit)


@app.get("/api/tools/contract/{reference_number}")
def t_contract(reference_number: str) -> dict:
    return tools.get_contract(reference_number)


@app.get("/api/tools/vendor")
def t_vendor(name: str) -> dict:
    return tools.vendor_profile(name)


@app.get("/api/tools/department")
def t_department(name: str, year: int | None = None) -> dict:
    return tools.department_spend(name, year)


@app.get("/api/tools/anomalies")
def t_anomalies(flag_type: str | None = None, department: str | None = None,
                vendor: str | None = None, limit: int = 15) -> dict:
    return tools.list_anomalies(flag_type, department, vendor, limit)
