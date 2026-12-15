"""FastAPI application.

Layering
--------
``api.py`` is deliberately thin: it validates the request, delegates to
``nl_query`` / ``anomalies`` / ``analytics``, and maps domain errors onto HTTP
status codes. No SQL, no prompt text, no statistics live here.

Run it with ``uvicorn src.api:app --reload`` or, for the whole package
(API + UI + data), ``python run.py``.
"""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

from . import __version__, analytics, anomalies, nl_query, schema
from .config import get_settings
from .db import QueryError, dataset_meta, execute_sql
from .ingest import build_database, ensure_database
from .llm import get_llm, provider_status

logger = logging.getLogger(__name__)
settings = get_settings()


# ---------------------------------------------------------------------------
# Lifespan
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    logging.basicConfig(
        level=getattr(logging, settings.log_level, logging.INFO),
        format="%(asctime)s %(levelname)-8s %(name)s: %(message)s",
    )
    logger.info("Starting support-ticket-intelligence v%s", __version__)
    try:
        report = ensure_database()
        logger.info(
            "Dataset ready: %s rows, as-of %s%s",
            report.rows_out,
            report.as_of,
            "" if report.rebuilt else " (cached)",
        )
    except Exception as exc:  # pragma: no cover - boot failure is fatal
        logger.error("Database initialisation failed: %s", exc)
        raise
    yield
    logger.info("Shutting down.")


app = FastAPI(
    title="Support Ticket Intelligence API",
    description=(
        "Natural-language analytics and anomaly detection over a customer-support "
        "ticket dataset. LLM -> SQL with a validated read-only execution path, plus a "
        "deterministic fallback planner so the service never returns a dead end."
    ),
    version=__version__,
    lifespan=lifespan,
    contact={"name": "DOTMappers AI Intern Assessment"},
    license_info={"name": "MIT"},
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[origin.strip() for origin in settings.cors_origins.split(",")] if settings.cors_origins != "*" else ["*"],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.middleware("http")
async def add_timing_header(request: Request, call_next):
    started = time.perf_counter()
    response = await call_next(request)
    response.headers["X-Process-Time-Ms"] = f"{(time.perf_counter() - started) * 1000:.1f}"
    return response


# ---------------------------------------------------------------------------
# Error handling
# ---------------------------------------------------------------------------
@app.exception_handler(QueryError)
async def query_error_handler(request: Request, exc: QueryError):
    return JSONResponse(
        status_code=422,
        content={
            "error": "unanswerable_query",
            "detail": str(exc),
            "hint": "Rephrase the question or inspect GET /schema for available fields.",
        },
    )


@app.exception_handler(ValueError)
async def value_error_handler(request: Request, exc: ValueError):
    return JSONResponse(status_code=400, content={"error": "bad_request", "detail": str(exc)})


# ---------------------------------------------------------------------------
# Request / response models
# ---------------------------------------------------------------------------
class QueryRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=3,
        max_length=500,
        description="A natural-language question about the ticket dataset.",
        examples=["Which agent resolved the most tickets this month?"],
    )
    max_rows: int | None = Field(
        default=None,
        ge=1,
        le=2000,
        description="Row cap for the result set. Defaults to MAX_RESULT_ROWS.",
    )
    use_llm: bool = Field(
        default=True,
        description="Set false to force the deterministic planner (useful for tests).",
    )

    @field_validator("question")
    @classmethod
    def _strip(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("question must not be blank")
        return cleaned


class HealthResponse(BaseModel):
    status: str
    version: str
    database: dict[str, Any]
    llm: dict[str, Any]
    providers: list[dict[str, Any]]
    config: dict[str, Any]


class TicketListResponse(BaseModel):
    total: int
    returned: int
    limit: int
    offset: int
    items: list[dict[str, Any]]


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.get("/", tags=["meta"], summary="Service card")
def root() -> dict[str, Any]:
    return {
        "service": "Support Ticket Intelligence",
        "version": __version__,
        "docs": "/docs",
        "ui": f"http://{settings.api_host}:{settings.ui_port}",
        "endpoints": {
            "health": "GET /health",
            "nl_query": "POST /query",
            "anomalies": "GET /anomalies",
            "overview": "GET /stats/overview",
            "tickets": "GET /tickets",
            "schema": "GET /schema",
            "examples": "GET /examples",
        },
    }


@app.get("/health", tags=["meta"], response_model=HealthResponse, summary="Liveness + dependency status")
def health() -> dict[str, Any]:
    """Never raises: degraded dependencies are reported as data, not as 5xx."""
    db_info = dataset_meta()
    provider = get_llm(settings)
    providers = provider_status(settings)

    status = "ok"
    if db_info["status"] != "ok" or db_info["row_count"] == 0:
        status = "degraded"
    elif provider is None:
        status = "degraded"  # deterministic planner only

    return {
        "status": status,
        "version": __version__,
        "database": db_info,
        "llm": {
            "active_provider": provider.name if provider else None,
            "model": provider.model if provider else None,
            "mode": settings.llm_provider,
            "fallback": "deterministic planner (always available)",
        },
        "providers": providers,
        "config": settings.as_public_dict(),
    }


@app.post("/query", tags=["query"], summary="Ask a natural-language question")
def query(payload: QueryRequest) -> dict[str, Any]:
    """Translate a question into SQL, execute it read-only, return rows + a grounded answer."""
    provider = get_llm(settings) if payload.use_llm else None

    # Anomaly questions are answered by the statistical engine, not by ad-hoc SQL.
    if nl_query.looks_like_anomaly_question(payload.question):
        result = nl_query.anomaly_answer(payload.question, settings=settings, llm=provider)
        return result.to_dict()

    result = nl_query.answer_question(
        payload.question,
        max_rows=payload.max_rows,
        settings=settings,
        llm=provider,
        use_llm=payload.use_llm,
    )
    return result.to_dict()


@app.get("/anomalies", tags=["analytics"], summary="Run every anomaly detector")
def get_anomalies(
    severity: Literal["critical", "high", "medium", "low"] | None = Query(
        default=None, description="Return findings at or above this severity."
    ),
    detector: str | None = Query(default=None, description="Run a single detector by name."),
    since: str | None = Query(default=None, pattern=r"^\d{4}-\d{2}-\d{2}$", description="created_date >= this"),
    until: str | None = Query(default=None, pattern=r"^\d{4}-\d{2}-\d{2}$", description="created_date <= this"),
    limit: int | None = Query(default=None, ge=1, le=100, description="Cap the number of findings."),
    narrate: bool = Query(default=False, description="Add an LLM-written operations summary."),
) -> dict[str, Any]:
    report = anomalies.detect(
        settings=settings, severity=severity, detector=detector, since=since, until=until, limit=limit
    ).to_dict()

    report["available_detectors"] = [
        {"name": name, "description": description} for name, description, _ in anomalies.DETECTORS
    ]
    if narrate:
        provider = get_llm(settings)
        report["narrative"] = anomalies.narrate(report, provider)
        if report["narrative"] is None:
            report["narrative_note"] = "No LLM backend available for narration."
    return report


@app.get("/stats/overview", tags=["analytics"], summary="Dashboard aggregates")
def get_overview() -> dict[str, Any]:
    return analytics.overview(settings=settings)


@app.get("/tickets", tags=["data"], response_model=TicketListResponse, summary="Filter the ticket table")
def list_tickets(
    status: str | None = Query(default=None, description="Open, Resolved or Escalated."),
    priority: str | None = Query(default=None, description="Low, Medium, High or Critical."),
    category: str | None = Query(default=None, description="Billing, Technical or General."),
    agent_id: str | None = Query(default=None, description="e.g. AGT-04."),
    search: str | None = Query(default=None, max_length=120, description="Substring of issue_summary."),
    unresolved_only: bool = Query(default=False),
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
) -> dict[str, Any]:
    clauses: list[str] = []
    params: list[Any] = []

    if status:
        clauses.append("status = ?")
        params.append(status.title())
    if priority:
        clauses.append("priority = ?")
        params.append(priority.title())
    if category:
        clauses.append("category = ?")
        params.append(category.title())
    if agent_id:
        clauses.append("agent_id = ?")
        params.append(agent_id.upper())
    if search:
        clauses.append("LOWER(issue_summary) LIKE ?")
        params.append(f"%{search.lower()}%")
    if unresolved_only:
        clauses.append("is_unresolved = 1")

    where = f" WHERE {' AND '.join(clauses)}" if clauses else ""

    total_result = execute_sql(f"SELECT COUNT(*) AS total FROM tickets{where}", params=params, max_rows=1)
    total = int(total_result.scalar() or 0)

    result = execute_sql(
        "SELECT ticket_id, created_at, category, priority, status, agent_id, "
        "response_time_hrs, resolution_time_hrs, pending_hrs, customer_rating, issue_summary "
        f"FROM tickets{where} ORDER BY created_at DESC LIMIT {limit} OFFSET {offset}",
        params=params,
        max_rows=limit,
    )

    return {
        "total": total,
        "returned": result.row_count,
        "limit": limit,
        "offset": offset,
        "items": result.as_dicts(),
    }


@app.get("/tickets/{ticket_id}", tags=["data"], summary="One ticket")
def get_ticket(ticket_id: str) -> dict[str, Any]:
    result = execute_sql(
        "SELECT * FROM tickets WHERE ticket_id = ?", params=[ticket_id.upper()], max_rows=1
    )
    if result.is_empty:
        raise HTTPException(status_code=404, detail=f"Ticket {ticket_id} not found")
    return result.as_dicts()[0]


@app.get("/schema", tags=["meta"], summary="Documented schema the LLM sees")
def get_schema() -> dict[str, Any]:
    return schema.describe_table()


@app.get("/examples", tags=["meta"], summary="Questions the system handles well")
def get_examples() -> dict[str, Any]:
    return {
        "questions": list(nl_query.SUGGESTIONS),
        "notes": "Anomaly wording ('anomalies', 'outliers', 'unusual') is routed to GET /anomalies.",
    }


@app.post("/admin/reingest", tags=["admin"], summary="Rebuild the database from source (force)")
def reingest(force: bool = Query(default=True)) -> dict[str, Any]:
    report = build_database(force=force)
    schema.refresh_catalog()
    return report.to_dict()
