"""Deterministic natural-language -> SQL planner (the no-LLM safety net).

Why this exists
---------------
The brief requires an LLM for natural-language understanding, and the LLM path is
the primary one. But a demo system that dies when the model is missing, rate
limited, or simply returns malformed JSON is not production-grade. This planner
covers the vocabulary an operations team actually uses, with zero external
calls, so the API always answers something useful.

It is also used to *repair* the LLM path: if the model's SQL fails to execute and
the self-correction retry also fails, we fall back to this plan rather than
returning an error page.

Safety
------
Every literal is chosen from a closed vocabulary defined in this file. No user
text is ever interpolated into the SQL string, so this path cannot be injected.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta

from .ingest import TABLE
from .schema import Catalog, get_catalog

MIN_CONFIDENCE = 0.35


@dataclass
class PlannedQuery:
    question: str
    sql: str
    confidence: float
    reasoning: str
    chart: str = "table"
    intent: str = "aggregate"
    signals: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "sql": self.sql,
            "confidence": round(self.confidence, 2),
            "reasoning": self.reasoning,
            "chart": self.chart,
            "intent": self.intent,
            "signals": self.signals,
        }


# ---------------------------------------------------------------------------
# Vocabulary
# ---------------------------------------------------------------------------
CATEGORY_WORDS = {"billing": "Billing", "technical": "Technical", "general": "General"}
PRIORITY_WORDS = {
    "critical": "Critical",
    "high": "High",
    "medium": "Medium",
    "low": "Low",
}
MONTH_WORDS = {
    name: index
    for index, name in enumerate(
        [
            "january",
            "february",
            "march",
            "april",
            "may",
            "june",
            "july",
            "august",
            "september",
            "october",
            "november",
            "december",
        ],
        start=1,
    )
}
DIMENSIONS: tuple[tuple[str, str, str], ...] = (
    ("agent", "agent_id", "agent"),
    ("category", "category", "category"),
    ("priority", "priority", "priority"),
    ("status", "status", "status"),
    ("issue", "issue_summary", "issue type"),
    ("month", "created_month", "month"),
    ("day of week", "created_dow", "day of week"),
    ("weekday", "created_dow", "day of week"),
    ("week", "created_week", "week"),
)


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower().replace("’", "'")).strip()


# ---------------------------------------------------------------------------
# Signal extraction
# ---------------------------------------------------------------------------
def _extract_time_window(q: str, catalog: Catalog) -> tuple[str | None, str | None]:
    """Return (where_clause, human_label)."""
    as_of = datetime.fromisoformat(catalog.as_of)
    as_of_date = as_of.date()

    if re.search(r"\btoday\b", q):
        return f"created_date = '{as_of_date.isoformat()}'", f"today ({as_of_date.isoformat()})"
    if re.search(r"\byesterday\b", q):
        day = (as_of_date - timedelta(days=1)).isoformat()
        return f"created_date = '{day}'", f"yesterday ({day})"

    if re.search(r"\b(this|current)\s+month\b", q):
        return (
            f"created_month = '{catalog.current_month}'",
            f"this month ({catalog.current_month_label})",
        )
    if re.search(r"\b(last|previous|prior)\s+month\b", q):
        year, month = (int(part) for part in catalog.current_month.split("-"))
        month -= 1
        if month == 0:
            month, year = 12, year - 1
        label = f"{year:04d}-{month:02d}"
        return f"created_month = '{label}'", f"last month ({label})"

    if re.search(r"\b(this|current)\s+week\b", q):
        return (
            f"created_date BETWEEN '{catalog.current_week_start}' AND '{catalog.current_week_end}'",
            f"this week ({catalog.current_week_start} to {catalog.current_week_end})",
        )
    if re.search(r"\b(last|previous|prior)\s+week\b", q):
        start = datetime.fromisoformat(catalog.current_week_start).date() - timedelta(days=7)
        end = start + timedelta(days=6)
        return (
            f"created_date BETWEEN '{start.isoformat()}' AND '{end.isoformat()}'",
            f"last week ({start.isoformat()} to {end.isoformat()})",
        )

    if re.search(r"\b(this|current)\s+(quarter|q[1-4])\b", q):
        quarter = (as_of.month - 1) // 3 + 1
        first = (quarter - 1) * 3 + 1
        months = ",".join(f"'{as_of.year:04d}-{m:02d}'" for m in range(first, first + 3))
        return f"created_month IN ({months})", f"{catalog.current_quarter_label}"

    if re.search(r"\b(this|current)\s+year\b", q):
        return f"substr(created_at, 1, 4) = '{as_of.year}'", f"{as_of.year}"

    match = re.search(r"\b(?:last|past|previous|recent)\s+(\d{1,3})\s+(day|days|week|weeks)\b", q)
    if match:
        amount = int(match.group(1))
        days = amount * 7 if match.group(2).startswith("week") else amount
        start = (as_of_date - timedelta(days=days)).isoformat()
        return (
            f"created_date BETWEEN '{start}' AND '{as_of_date.isoformat()}'",
            f"last {days} days",
        )

    # Explicit month name, optionally with a year.
    for name, number in MONTH_WORDS.items():
        if re.search(rf"\b{name}\b", q):
            year_match = re.search(r"\b(20\d{2})\b", q)
            year = int(year_match.group(1)) if year_match else as_of.year
            label = f"{year:04d}-{number:02d}"
            return f"created_month = '{label}'", f"{name.title()} {year}"

    year_match = re.search(r"\b(20\d{2})\b", q)
    if year_match:
        return f"substr(created_at, 1, 4) = '{year_match.group(1)}'", year_match.group(1)

    return None, None


def _extract_filters(q: str, catalog: Catalog) -> tuple[list[str], list[str]]:
    clauses: list[str] = []
    signals: list[str] = []

    # "not resolved within 12 hours" is a duration test that already covers both
    # still-open and eventually-resolved tickets, so it must suppress the generic
    # unresolved filter further down.
    sla_match = re.search(
        r"(?:not|never|wasn'?t|were not)\s+(?:been\s+)?resolved\s+(?:with)?in\s+(\d{1,3}(?:\.\d+)?)\s*(hour|hr|day)s?",
        q,
    ) or re.search(r"\btook\s+(?:more than|over)\s+(\d{1,3}(?:\.\d+)?)\s*(hour|hr|day)s?\s+to\s+resolve\b", q)

    # --- status (check 'unresolved' before 'resolved') --------------------
    if sla_match:
        # The duration test in the WHERE clause already encodes the resolution
        # state, so no status filter is added here.
        pass
    elif re.search(r"\bunresolved\b|\bnot\s+(?:yet\s+)?resolved\b|\bpending\b|\bbacklog\b", q):
        clauses.append("is_unresolved = 1")
        signals.append("filter: unresolved")
    elif re.search(r"\bescalated\b", q):
        clauses.append("is_escalated = 1")
        signals.append("filter: escalated")
    elif re.search(r"\bresolved\b|\bclosed\b", q):
        clauses.append("is_resolved = 1")
        signals.append("filter: resolved")
    elif re.search(r"\bopen\b", q):
        clauses.append("status = 'Open'")
        signals.append("filter: open")

    # --- category ---------------------------------------------------------
    for word, value in CATEGORY_WORDS.items():
        if re.search(rf"\b{word}\b", q):
            clauses.append(f"category = '{value}'")
            signals.append(f"filter: category={value}")
            break

    # --- priority ---------------------------------------------------------
    rank_words = re.search(r"\b(high|medium|low)\s*(?:or|and)\s*(high|medium|low|critical)\b", q)
    if rank_words:
        ranks = {
            "low": 1,
            "medium": 2,
            "high": 3,
            "critical": 4,
        }
        first = ranks[rank_words.group(1)]
        second = ranks[rank_words.group(2)]
        clauses.append(f"priority_rank >= {min(first, second)}")
        signals.append(f"filter: priority_rank>={min(first, second)}")
    else:
        for word, value in PRIORITY_WORDS.items():
            if re.search(rf"\b{word}\b", q):
                clauses.append(f"priority = '{value}'")
                signals.append(f"filter: priority={value}")
                break

    # --- agent ------------------------------------------------------------
    agent_match = re.search(r"\bagt[-\s]?(\d{1,2})\b", q)
    if agent_match:
        agent_code = f"AGT-{int(agent_match.group(1)):02d}"
        if agent_code in catalog.agents:
            clauses.append(f"agent_id = '{agent_code}'")
            signals.append(f"filter: agent={agent_code}")

    # --- rating thresholds ------------------------------------------------
    rating_match = re.search(
        r"\bratings?\s*(?:below|under|less than|lower than|of at most|<=?)\s*([1-5])\b", q
    )
    if rating_match:
        clauses.append(f"customer_rating < {int(rating_match.group(1))}")
        signals.append(f"filter: rating<{rating_match.group(1)}")
    rating_above = re.search(
        r"\bratings?\s*(?:above|over|greater than|higher than|of at least|>=?)\s*([1-5])\b", q
    )
    if rating_above:
        clauses.append(f"customer_rating >= {int(rating_above.group(1))}")
        signals.append(f"filter: rating>={rating_above.group(1)}")
    if re.search(r"\blank of rating\b|\bunrated\b|\bno rating\b", q):
        clauses.append("customer_rating IS NULL")
        signals.append("filter: unrated")

    # --- "not resolved within N hours" -----------------------------------
    if sla_match:
        amount = float(sla_match.group(1))
        if sla_match.group(2).startswith("day"):
            amount *= 24
        clauses.append(f"(resolution_time_hrs IS NULL OR resolution_time_hrs > {amount:g})")
        signals.append(f"filter: resolution>={amount:g}h")

    # --- "older than N hours/days" ---------------------------------------
    older = re.search(r"(?:older|pending|waiting|open|age[ds]?)\s*(?:than|over|more than|for)?\s*(\d{1,4})\s*(hour|hr|day|week)s?", q)
    if older:
        amount = float(older.group(1))
        unit = older.group(2)
        if unit.startswith("day"):
            amount *= 24
        elif unit.startswith("week"):
            amount *= 168
        clauses.append(f"pending_hrs > {amount:g}")
        signals.append(f"filter: pending>{amount:g}h")

    # --- SLA flag ---------------------------------------------------------
    if re.search(r"\bsla\b|\bbreach(ed)?\b", q):
        clauses.append("sla_breached = 1")
        signals.append("filter: sla_breached")

    return clauses, signals


def _extract_metric(q: str) -> tuple[str, str, str]:
    """Return (select_expression, default_alias, human_label)."""
    wants_count = bool(re.search(r"\bhow many\b|\bcount\b|\bnumber of\b|\bhow much\b", q))
    wants_avg = bool(re.search(r"\baverage\b|\bavg\b|\bmean\b", q))
    wants_median = bool(re.search(r"\bmedian\b", q))
    wants_sum = bool(re.search(r"\btotal\b|\bsum\b", q))
    wants_max = bool(re.search(r"\b(?:longest|maximum|max|highest time)\b", q))
    wants_min = bool(re.search(r"\b(?:shortest|minimum|min|fastest)\b", q))

    if "rating" in q or "satisfaction" in q or "csat" in q:
        target, alias, label = "customer_rating", "avg_rating", "customer rating"
    elif re.search(
        r"\bresolution\s*time|\bresolve[d]?\s+time|\btime\s+to\s+resolve|\bhandle\s+time|"
        r"\bhours?\s+to\s+resolve|\bresolution\b|\bhow\s+long.*\b(resolve|resolution)",
        q,
    ):
        target, alias, label = "resolution_time_hrs", "avg_resolution_time_hrs", "resolution time (hours)"
    elif re.search(r"\bresponse\s*time|\bfirst\s*response|\breply\s*time|\brespond(ed|s)?\s+(within|in)\b", q):
        target, alias, label = "response_time_hrs", "avg_response_time_hrs", "first response time (hours)"
    elif re.search(r"\b(pending|waiting)\s*(time|hours)|\bage\b|\bhow long\b|\boldest\b", q):
        target, alias, label = "pending_hrs", "avg_pending_hrs", "pending time (hours)"
    else:
        target, alias, label = "", "", ""

    if target and wants_avg:
        return f"ROUND(AVG({target}), 2)", alias, f"average {label}"
    if target and wants_median:
        return f"ROUND(AVG({target}), 2)", alias, f"average {label}"
    if target and wants_max:
        return f"ROUND(MAX({target}), 2)", alias.replace("avg_", "max_"), f"longest {label}"
    if target and wants_min:
        return f"ROUND(MIN({target}), 2)", alias.replace("avg_", "min_"), f"shortest {label}"
    if target and wants_sum:
        return f"ROUND(SUM({target}), 2)", alias.replace("avg_", "total_"), f"total {label}"
    if target and wants_count:
        return f"COUNT({target})", "rated_ticket_count" if target == "customer_rating" else "ticket_count", f"tickets with {label}"
    if target:
        return f"ROUND(AVG({target}), 2)", alias, f"average {label}"

    if wants_sum and not wants_count:
        return "COUNT(*)", "ticket_count", "ticket count"
    return "COUNT(*)", "ticket_count", "ticket count"


def _extract_dimension(q: str) -> tuple[str | None, str | None]:
    for word, column, label in DIMENSIONS:
        if re.search(rf"\b{re.escape(word)}", q):
            return column, label
    return None, None


def _extract_limit(q: str, default: int) -> int:
    match = re.search(r"\btop\s+(\d{1,3})\b", q) or re.search(r"\bfirst\s+(\d{1,3})\b", q)
    if match:
        return max(1, min(200, int(match.group(1))))
    return default


def _percentage_condition(q: str) -> str | None:
    """Numerator of a 'what percentage of X ... are Y' question, as a SQL predicate."""
    band = re.search(r"\brated\s+(\d)(?:\s*(?:or|and|-|to)\s*(\d))?", q)
    if band:
        low = int(band.group(1))
        high = int(band.group(2)) if band.group(2) else low
        return f"customer_rating BETWEEN {min(low, high)} AND {max(low, high)}"

    star = re.search(r"\b([1-5])[\s-]?stars?\b", q)
    if star:
        return f"customer_rating = {int(star.group(1))}"

    if re.search(r"\bunresolved\b|\bopen\b|\bpending\b", q):
        return "is_unresolved = 1"
    if re.search(r"\bescalated\b", q):
        return "is_escalated = 1"
    if re.search(r"\bresolved\b", q):
        return "is_resolved = 1"
    if re.search(r"\bsla\b|\bbreach", q):
        return "sla_breached = 1"
    return None


# ---------------------------------------------------------------------------
# Planner
# ---------------------------------------------------------------------------
def plan(question: str, catalog: Catalog | None = None) -> PlannedQuery | None:
    """Build a deterministic SQL plan, or ``None`` when the question is out of scope."""
    question = (question or "").strip()
    if not question:
        return None
    catalog = catalog or get_catalog()
    q = _norm(question)

    signals: list[str] = []
    confidence = 0.40

    is_list = bool(re.search(r"\b(show|list|display|give me|find|which tickets|all|tickets with)\b", q))
    is_rank = bool(re.search(
        r"\b(which|who|what)\b.*\b(most|least|fewest|highest|lowest|best|worst|top|bottom|many)\b", q
    )) or bool(re.search(r"\b(most|least|highest|lowest|top)\b.*\b(agent|category|priority|status|issue)\b", q))
    is_anomaly = bool(re.search(r"\banomal|outlier|unusual|abnormal|spike|suspicious\b", q))

    where, time_label = _extract_time_window(q, catalog)
    filters, filter_signals = _extract_filters(q, catalog)
    clauses = list(filters)
    if where:
        clauses.append(where)
        signals.append(f"time: {time_label}")
    signals.extend(filter_signals)

    metric_expr, alias, metric_label = _extract_metric(q)
    dimension, dimension_label = _extract_dimension(q)

    # If the dimension is already constrained by a filter ("Technical category
    # tickets"), grouping by it would collapse the answer to one row. Drop it.
    if dimension and any(dimension in clause for clause in clauses):
        signals.append(f"dimension '{dimension}' implied by filter — grouping skipped")
        dimension, dimension_label = None, None

    if metric_expr != "COUNT(*)":
        confidence += 0.15
        signals.append(f"metric: {metric_label}")
    if dimension:
        confidence += 0.12
        signals.append(f"dimension: {dimension}")
    if where:
        confidence += 0.08
    if filters:
        confidence += 0.08

    where_sql = f" WHERE {' AND '.join(clauses)}" if clauses else ""
    order_dir = "DESC"
    if re.search(r"\b(lowest|least|fewest|smallest|minimum|worst|bottom)\b", q):
        order_dir = "ASC"

    # ---- percentage intent ----------------------------------------------
    is_pct = bool(re.search(r"\b(percentage|percent|share|proportion)\b|%", q))
    if is_pct:
        condition = _percentage_condition(q)
        if condition:
            base_clauses = [
                clause
                for clause in clauses
                if clause != condition and "customer_rating" not in clause
            ]
            base_where = f" WHERE {' AND '.join(base_clauses)}" if base_clauses else ""
            sql = (
                f"SELECT ROUND(100.0 * SUM(CASE WHEN {condition} THEN 1 ELSE 0 END) / COUNT(*), 1) AS pct, "
                f"COUNT(*) AS ticket_count FROM {TABLE}{base_where}"
            )
            return PlannedQuery(
                question=question,
                sql=sql,
                confidence=min(0.88, confidence + 0.15),
                reasoning=f"Computed the share of tickets where {condition.replace('_', ' ')}.",
                chart="kpi",
                intent="percentage",
                signals=signals + [f"numerator: {condition}"],
            )

    # ---- anomaly intent --------------------------------------------------
    if is_anomaly:
        column = (
            "response_time_hrs"
            if re.search(r"\bresponse", q)
            else "pending_hrs"
            if re.search(r"\b(pending|waiting|age)\b", q)
            else "resolution_time_hrs"
        )
        anomaly_clauses = list(clauses)
        anomaly_clauses.append(f"{column} IS NOT NULL")
        sql = (
            "SELECT ticket_id, created_at, category, priority, status, agent_id, "
            f"{column} FROM {TABLE} WHERE {' AND '.join(anomaly_clauses)} "
            f"ORDER BY {column} DESC LIMIT 10"
        )
        window = f" for {time_label}" if time_label else " overall"
        return PlannedQuery(
            question=question,
            sql=sql,
            confidence=min(0.9, confidence + 0.1),
            reasoning=f"Surfaced the most extreme {column} values{window} for review.",
            chart="bar",
            intent="anomaly",
            signals=signals,
        )

    # ---- ranking ---------------------------------------------------------
    if is_rank and dimension:
        group_expr = metric_expr
        sql = (
            f"SELECT {dimension}, {group_expr} AS {alias} "
            f"FROM {TABLE}{where_sql} GROUP BY {dimension} "
            f"ORDER BY {alias} {order_dir}, {dimension} ASC LIMIT 1"
        )
        return PlannedQuery(
            question=question,
            sql=sql,
            confidence=min(0.92, confidence + 0.15),
            reasoning=f"Ranked {dimension_label} by {metric_label} and returned the {'highest' if order_dir == 'DESC' else 'lowest'}.",
            chart="bar",
            intent="ranking",
            signals=signals,
        )

    # ---- list ------------------------------------------------------------
    wants_average = bool(re.search(r"\baverage\b|\bavg\b|\bmean\b", q))
    if is_list and not wants_average and not is_rank and not re.search(r"\bhow many\b|\bnumber of\b", q):
        columns = (
            "ticket_id, created_at, category, priority, status, agent_id, "
            "resolution_time_hrs, pending_hrs, customer_rating"
        )
        sql = (
            f"SELECT {columns} FROM {TABLE}{where_sql} "
            f"ORDER BY created_at DESC LIMIT {_extract_limit(q, 50)}"
        )
        return PlannedQuery(
            question=question,
            sql=sql,
            confidence=min(0.85, confidence + 0.05),
            reasoning="Listed the matching tickets, newest first.",
            chart="table",
            intent="list",
            signals=signals,
        )

    # ---- group-by aggregate ---------------------------------------------
    if dimension and not re.search(r"\bhow many\b|\bnumber of\b", q):
        sql = (
            f"SELECT {dimension}, {metric_expr} AS {alias} "
            f"FROM {TABLE}{where_sql} GROUP BY {dimension} "
            f"ORDER BY {alias} {order_dir} LIMIT 20"
        )
        return PlannedQuery(
            question=question,
            sql=sql,
            confidence=min(0.9, confidence + 0.1),
            reasoning=f"Grouped by {dimension_label} and computed {metric_label}.",
            chart="bar",
            intent="group_by",
            signals=signals,
        )

    # ---- scalar aggregate ------------------------------------------------
    sql = f"SELECT {metric_expr} AS {alias} FROM {TABLE}{where_sql}"
    if metric_expr == "COUNT(*)":
        confidence = max(confidence, 0.6)
    if metric_expr.startswith("ROUND(AVG(customer_rating)") and "customer_rating" in where_sql:
        pass
    # For rating averages also return the sample size so the answer is honest.
    if metric_expr.startswith("ROUND(AVG(customer_rating)"):
        sql = (
            f"SELECT {metric_expr} AS {alias}, COUNT(customer_rating) AS rated_ticket_count "
            f"FROM {TABLE}{where_sql}"
        )

    if not clauses and metric_expr == "COUNT(*)" and not dimension:
        # A bare "count everything" is only meaningful if the user actually asked
        # for a count. Otherwise we refuse to answer rather than return noise.
        asked_for_count = bool(re.search(r"\bhow many\b|\bnumber of\b|\bcount\b|\btotal\b", q))
        if not asked_for_count:
            return None
        confidence = max(confidence, 0.55)

    return PlannedQuery(
        question=question,
        sql=sql,
        confidence=min(0.9, confidence),
        reasoning=f"Computed {metric_label}{' for ' + time_label if time_label else ''}.",
        chart="kpi",
        intent="aggregate",
        signals=signals,
    )
