"""Semantic layer: a curated, human-readable description of the data.

A raw ``CREATE TABLE`` dump is a poor prompt. Two things do most of the work in
making text-to-SQL reliable:

* **Documented columns** — the model is told what ``age_hrs`` means and when to
  prefer it over arithmetic on ``created_at``.
* **Grounded literals** — the exact category/priority/status/agent values and the
  dataset's date anchor are injected, so the model stops inventing values like
  ``'P1'`` or ``'In Progress'`` and stops resolving "this month" against today.

This module builds that catalogue once per process and renders it for prompts.
"""

from __future__ import annotations

import calendar
import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from functools import lru_cache
from typing import Any

from .config import Settings, get_settings
from .db import dataset_meta, execute_sql
from .ingest import TABLE

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Column documentation
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ColumnDoc:
    name: str
    sql_type: str
    description: str
    example: str = ""


COLUMN_DOCS: tuple[ColumnDoc, ...] = (
    ColumnDoc("ticket_id", "TEXT", "Unique ticket identifier.", "TKT-001"),
    ColumnDoc("created_at", "TEXT", "Ticket creation timestamp, 'YYYY-MM-DD HH:MM:SS'. Use string comparison for date filters.", "2024-02-05 11:14:00"),
    ColumnDoc("created_date", "TEXT", "Creation date only, 'YYYY-MM-DD'.", "2024-02-05"),
    ColumnDoc("created_month", "TEXT", "Creation month, 'YYYY-MM'. Best column for monthly grouping.", "2024-02"),
    ColumnDoc("created_week", "TEXT", "ISO week label, e.g. '2024-W05'.", "2024-W05"),
    ColumnDoc("created_dow", "TEXT", "Day of week name, e.g. 'Monday'.", "Monday"),
    ColumnDoc("category", "TEXT", "Issue category. One of: Billing, Technical, General.", "Billing"),
    ColumnDoc("priority", "TEXT", "Ticket urgency. One of: Low, Medium, High, Critical.", "High"),
    ColumnDoc("status", "TEXT", "Current status. One of: Open, Resolved, Escalated. Open and Escalated are both unresolved.", "Resolved"),
    ColumnDoc("response_time_hrs", "REAL", "Hours from creation to first agent response. NULL only if unknown.", "0.5"),
    ColumnDoc("resolution_time_hrs", "REAL", "Hours from creation to resolution. NULL for unresolved tickets.", "2.3"),
    ColumnDoc("agent_id", "TEXT", "Assigned support agent, format 'AGT-NN'.", "AGT-04"),
    ColumnDoc("customer_rating", "REAL", "Post-resolution CSAT score 1-5 (NULL when unresolved).", "4"),
    ColumnDoc("issue_summary", "TEXT", "Short free-text description of the problem.", "Incorrect charge on invoice"),
    ColumnDoc("resolved_at", "TEXT", "created_at + resolution_time_hrs, 'YYYY-MM-DD HH:MM:SS'. NULL when unresolved.", "2024-02-05 13:32:00"),
    ColumnDoc("is_resolved", "INTEGER", "1 when status = 'Resolved', else 0. Prefer this over string comparison.", "1"),
    ColumnDoc("is_unresolved", "INTEGER", "1 when status is Open or Escalated, else 0.", "0"),
    ColumnDoc("is_escalated", "INTEGER", "1 when status = 'Escalated', else 0.", "0"),
    ColumnDoc("age_hrs", "REAL", "Hours from created_at to the dataset as-of timestamp. For unresolved tickets this is how long it has been waiting.", "180.5"),
    ColumnDoc("pending_hrs", "REAL", "age_hrs but NULL for resolved tickets — use this for 'how long has it been open'.", "180.5"),
    ColumnDoc("priority_rank", "INTEGER", "Numeric priority: Low=1, Medium=2, High=3, Critical=4. Use for 'High or Critical'.", "3"),
    ColumnDoc("rating_bucket", "TEXT", "Positive (4-5), Neutral (3), Negative (1-2), or NULL when unrated.", "Positive"),
    ColumnDoc("sla_breached", "INTEGER", "1 when the ticket is unresolved, High/Critical, and older than 24 hours.", "0"),
    ColumnDoc("resolution_before_response", "INTEGER", "1 when resolution_time_hrs < response_time_hrs (data-quality flag).", "0"),
)

COLUMN_TYPES: dict[str, str] = {doc.name: doc.sql_type for doc in COLUMN_DOCS}


# ---------------------------------------------------------------------------
# Catalogue
# ---------------------------------------------------------------------------
@dataclass
class Catalog:
    """Everything the prompt needs to know about the live dataset."""

    as_of: str
    as_of_date: str
    current_month: str
    current_month_label: str
    current_week_start: str
    current_week_end: str
    current_quarter_label: str
    data_start: str
    data_end: str
    row_count: int
    categories: list[str] = field(default_factory=list)
    priorities: list[str] = field(default_factory=list)
    statuses: list[str] = field(default_factory=list)
    agents: list[str] = field(default_factory=list)
    months: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "as_of": self.as_of,
            "as_of_date": self.as_of_date,
            "current_month": self.current_month,
            "current_week_start": self.current_week_start,
            "current_week_end": self.current_week_end,
            "data_start": self.data_start,
            "data_end": self.data_end,
            "row_count": self.row_count,
            "categories": self.categories,
            "priorities": self.priorities,
            "statuses": self.statuses,
            "agents": self.agents,
            "months": self.months,
        }


def _distinct(column: str) -> list[str]:
    try:
        result = execute_sql(
            f"SELECT DISTINCT {column} AS value FROM {TABLE} "
            f"WHERE {column} IS NOT NULL ORDER BY {column}",
            max_rows=200,
        )
        return [str(row[0]) for row in result.rows]
    except Exception as exc:  # pragma: no cover - defensive
        logger.warning("Could not read distinct %s: %s", column, exc)
        return []


@lru_cache(maxsize=4)
def get_catalog(refresh_token: int = 0, db_path_str: str = "") -> Catalog:
    """Build (and cache) the dataset catalogue."""
    settings: Settings = get_settings()
    meta = dataset_meta()
    as_of_raw = meta.get("as_of") or datetime.now().isoformat(timespec="seconds")
    try:
        as_of = datetime.fromisoformat(as_of_raw)
    except ValueError:
        as_of = datetime.now()

    month_start = as_of.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    if month_start.month == 12:
        next_month = month_start.replace(year=month_start.year + 1, month=1)
    else:
        next_month = month_start.replace(month=month_start.month + 1)
    month_end = next_month - timedelta(days=1)

    week_start = as_of - timedelta(days=as_of.weekday())
    week_start = week_start.replace(hour=0, minute=0, second=0, microsecond=0)

    quarter = (as_of.month - 1) // 3 + 1

    bounds: tuple[str, str] = ("", "")
    try:
        result = execute_sql(
            f"SELECT MIN(created_at), MAX(created_at) FROM {TABLE}", max_rows=1
        )
        if result.rows:
            bounds = (str(result.rows[0][0] or ""), str(result.rows[0][1] or ""))
    except Exception:  # pragma: no cover
        pass

    return Catalog(
        as_of=as_of.isoformat(sep=" ", timespec="minutes"),
        as_of_date=as_of.strftime("%Y-%m-%d"),
        current_month=as_of.strftime("%Y-%m"),
        current_month_label=f"{calendar.month_name[as_of.month]} {as_of.year}",
        current_week_start=week_start.strftime("%Y-%m-%d"),
        current_week_end=(week_start + timedelta(days=6)).strftime("%Y-%m-%d"),
        current_quarter_label=f"Q{quarter} {as_of.year}",
        data_start=bounds[0],
        data_end=bounds[1],
        row_count=int(meta.get("row_count") or 0),
        categories=_distinct("category"),
        priorities=_distinct("priority"),
        statuses=_distinct("status"),
        agents=_distinct("agent_id"),
        months=_distinct("created_month"),
    )


def refresh_catalog() -> Catalog:
    """Invalidate the cache (call after a rebuild)."""
    get_catalog.cache_clear()
    return get_catalog(0, "")


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------
def render_schema(catalog: Catalog | None = None, include_examples: bool = True) -> str:
    """Render the column catalogue as prompt-friendly text."""
    catalog = catalog or get_catalog()
    lines = [
        f"TABLE {TABLE}  ({catalog.row_count} rows, one row per support ticket)",
        "",
        "columns:",
    ]
    for doc in COLUMN_DOCS:
        example = f"   e.g. {doc.example}" if (include_examples and doc.example) else ""
        lines.append(f"  - {doc.name} ({doc.sql_type}): {doc.description}{example}")

    lines += [
        "",
        "distinct values:",
        f"  - category: {', '.join(catalog.categories)}",
        f"  - priority: {', '.join(catalog.priorities)}  (priority_rank 1-4, Critical highest)",
        f"  - status: {', '.join(catalog.statuses)}  (Resolved = closed; Open/Escalated = unresolved)",
        f"  - agent_id: {', '.join(catalog.agents)}",
        f"  - created_month: {', '.join(catalog.months)}",
    ]
    return "\n".join(lines)


def render_time_context(catalog: Catalog | None = None) -> str:
    """The date anchor block — the single biggest fix for 'this month' queries."""
    catalog = catalog or get_catalog()
    return "\n".join(
        [
            "DATE CONTEXT (authoritative — do not use today's real date):",
            f"  - The dataset is a frozen snapshot. Its as-of moment is {catalog.as_of}.",
            f"  - Tickets span {catalog.data_start} to {catalog.data_end}.",
            f"  - 'today' = {catalog.as_of_date}",
            f"  - 'this month' / 'this month so far' = {catalog.current_month} (use created_month = '{catalog.current_month}')",
            f"  - 'this week' = {catalog.current_week_start} to {catalog.current_week_end} "
            f"(use created_date BETWEEN '{catalog.current_week_start}' AND '{catalog.current_week_end}')",
            f"  - 'this quarter' = {catalog.current_quarter_label}",
            f"  - 'last N days' means the N days ending on {catalog.as_of_date}.",
            "  - If a requested period has no data, still run the query and return 0 rows rather than substituting a different period.",
        ]
    )


def describe_table() -> dict[str, Any]:
    """JSON description of the semantic layer, exposed at ``GET /schema``."""
    catalog = get_catalog()
    return {
        "table": TABLE,
        "row_count": catalog.row_count,
        "as_of": catalog.as_of,
        "columns": [
            {"name": d.name, "type": d.sql_type, "description": d.description, "example": d.example}
            for d in COLUMN_DOCS
        ],
        "distinct_values": {
            "category": catalog.categories,
            "priority": catalog.priorities,
            "status": catalog.statuses,
            "agent_id": catalog.agents,
            "created_month": catalog.months,
        },
        "date_context": {
            "as_of": catalog.as_of,
            "current_month": catalog.current_month,
            "current_week_start": catalog.current_week_start,
            "current_week_end": catalog.current_week_end,
            "data_start": catalog.data_start,
            "data_end": catalog.data_end,
        },
    }
