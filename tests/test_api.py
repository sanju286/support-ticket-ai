"""API contract tests (no LLM required — the planner answers)."""

from __future__ import annotations


def test_root_lists_endpoints(client):
    body = client.get("/").json()
    assert "endpoints" in body
    assert "nl_query" in body["endpoints"]


def test_health_is_ok_and_reports_db(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] in {"ok", "degraded"}
    assert body["database"]["row_count"] == 500
    assert "providers" in body
    assert body["database"]["as_of"]


def test_health_never_exposes_secrets(client):
    body = client.get("/health").json()
    serialised = str(body)
    assert "GROQ_API_KEY" not in serialised
    assert "HF_API_TOKEN" not in serialised


def test_query_endpoint_answers(client):
    response = client.post(
        "/query", json={"question": "How many tickets are currently open?", "use_llm": False}
    )
    assert response.status_code == 200
    body = response.json()
    assert body["row_count"] == 1
    assert body["rows"][0][0] == 111
    assert body["sql"].lower().startswith("select")
    assert body["path"] == "fallback"


def test_query_rejects_empty_question(client):
    assert client.post("/query", json={"question": ""}).status_code == 422
    assert client.post("/query", json={"question": "   "}).status_code == 422


def test_query_rejects_oversized_question(client):
    assert client.post("/query", json={"question": "a" * 600}).status_code == 422


def test_query_returns_422_for_unmappable_question(client):
    response = client.post("/query", json={"question": "zzzz qqqq", "use_llm": False})
    assert response.status_code == 422
    assert response.json()["error"] == "unanswerable_query"


def test_anomalies_endpoint(client):
    body = client.get("/anomalies").json()
    assert body["summary"]["total_anomalies"] >= 1
    assert body["available_detectors"]
    assert body["anomalies"][0]["severity"]


def test_anomalies_severity_filter(client):
    body = client.get("/anomalies", params={"severity": "critical"}).json()
    assert all(a["severity"] == "critical" for a in body["anomalies"])


def test_anomalies_rejects_bad_date(client):
    assert client.get("/anomalies", params={"since": "not-a-date"}).status_code == 422


def test_overview_kpis(client):
    body = client.get("/stats/overview").json()
    kpis = body["kpis"]
    assert kpis["total_tickets"] == 500
    assert kpis["resolved_tickets"] + kpis["unresolved_tickets"] == 500
    assert 0 <= kpis["avg_csat"] <= 5
    assert len(body["agents"]) == 12


def test_ticket_listing_filters_and_paginates(client):
    body = client.get("/tickets", params={"limit": 5, "priority": "Critical"}).json()
    assert body["returned"] == 5
    assert body["total"] >= 5
    assert all(item["priority"] == "Critical" for item in body["items"])


def test_ticket_listing_search(client):
    body = client.get("/tickets", params={"search": "invoice", "limit": 20}).json()
    assert body["total"] > 0
    assert all("invoice" in item["issue_summary"].lower() for item in body["items"])


def test_single_ticket_and_404(client):
    assert client.get("/tickets/TKT-001").status_code == 200
    assert client.get("/tickets/DOES-NOT-EXIST").status_code == 404


def test_schema_is_documented(client):
    body = client.get("/schema").json()
    names = {column["name"] for column in body["columns"]}
    assert {"ticket_id", "priority", "sla_breached", "pending_hrs"} <= names
    assert body["distinct_values"]["priority"]


def test_anomaly_question_routes_to_engine(client):
    body = client.post(
        "/query", json={"question": "Are there any anomalies in resolution times?", "use_llm": False}
    ).json()
    assert body["path"] == "anomaly_engine"
    assert body["row_count"] >= 1
