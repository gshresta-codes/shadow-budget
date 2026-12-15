from fastapi.testclient import TestClient

from shadow_budget.api import app


def test_health_tools_and_mcp(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with TestClient(app) as c:
        h = c.get("/healthz").json()
        assert h["ok"] and h["contracts"] == 3000 and h["llm_enabled"] is False
        assert c.get("/api/tools/vendor", params={"name": "kestrel"}).json()["found"]
        assert c.post("/api/ask", json={"question": "hello?"}).status_code == 503
        r = c.post("/mcp/", headers={"accept": "application/json, text/event-stream"}, json={
            "jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}})
        assert r.status_code == 200
        names = {t["name"] for t in r.json()["result"]["tools"]}
        assert "search_contracts" in names


def test_rate_limit(monkeypatch):
    from shadow_budget import api

    monkeypatch.setattr(api, "RATE_LIMIT_PER_IP_PER_HOUR", 2)
    lim = api._Limiter()
    lim.check("1.2.3.4"); lim.check("1.2.3.4")
    try:
        lim.check("1.2.3.4")
        raise AssertionError("expected 429")
    except api.HTTPException as e:
        assert e.status_code == 429


def test_web_app_is_anthropic_only(monkeypatch):
    from shadow_budget import agent, api

    seen = {}

    def fake_ask(question, **kw):
        seen.update(kw, question=question)
        return agent.AgentResult(question=question, answer="ok")

    monkeypatch.setenv("ANTHROPIC_API_KEY", "dummy-not-used")
    monkeypatch.setattr(api.agent, "ask", fake_ask)
    c = TestClient(app)  # no `with`: the MCP lifespan can only run once per process
    assert c.post("/api/ask", json={"question": "hello?"}).json()["answer"] == "ok"
    assert seen["provider"] == "anthropic" and seen["model"] == api.WEB_MODEL
    assert api.WEB_MODEL.startswith("claude-")
