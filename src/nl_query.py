"""Natural-language question -> grounded answer.

The pipeline, in order:

1. **Guard** — reject empty / oversized / obviously out-of-scope input early.
2. **LLM plan** — the model receives the documented schema, the grounded literal
   values, the dataset's date anchor and six worked examples, and must return
   ``{"sql", "reasoning", "chart"}``.
3. **Validate + execute** against the read-only SQLite handle.
4. **Self-correct once** — if execution fails, the model sees its own SQL plus
   the SQLite error, and rewrites.
5. **Deterministic fallback** — if the LLM is absent or still failing, the
   rule-based planner takes over so the endpoint never returns a dead end.
6. **Grounded answer** — numbers are formatted from the result set in Python;
   the LLM is *never* allowed to state a figure that is not in the rows.

Every response carries provenance: which provider answered, which path was taken,
how many attempts, the executed SQL and per-stage timings.
"""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any

from . import anomalies as anomaly_engine
from . import prompts
from .config import Settings, get_settings
from .db import QueryError, QueryResult, execute_sql
from .fallback_planner import MIN_CONFIDENCE, PlannedQuery, plan as deterministic_plan
from .llm import LLMError, LLMProvider, extract_json_object, get_llm
from .schema import Catalog, get_catalog

logger = logging.getLogger(__name__)

MAX_QUESTION_CHARS = 500

SUGGESTIONS = (
    "How many tickets are currently open?",
    "Which agent resolved the most tickets this month?",
    "Show me all Critical tickets not resolved within 12 hours.",
    "What is the average customer rating for Technical category tickets?",
    "Are there any anomalies in resolution times this week?",
    "How many unresolved High or Critical tickets are older than 24 hours?",
    "Which category has the slowest average first response time?",
    "What percentage of resolved tickets were rated 4 or 5?",
)

#: Alias -> human label used when phrasing the answer.
ALIAS_LABELS = {
    "ticket_count": "ticket count",
    "open_ticket_count": "open tickets",
    "resolved_tickets": "resolved tickets",
    "avg_rating": "average customer rating",
    "avg_resolution_time_hrs": "average resolution time",
    "avg_response_time_hrs": "average first response time",
    "avg_pending_hrs": "average pending time",
    "rated_ticket_count": "rated tickets",
    "breached_count": "SLA-breached tickets",
    "pct": "percentage",
}


# ---------------------------------------------------------------------------
# Response model
# ---------------------------------------------------------------------------
@dataclass
class NLQueryResult:
    question: str
    answer: str
    sql: str | None = None
    columns: list[str] = field(default_factory=list)
    rows: list[list[Any]] = field(default_factory=list)
    row_count: int = 0
    truncated: bool = False
    chart: str = "table"
    confidence: float = 0.0
    reasoning: str = ""
    provider: str = "fallback"
    model: str = "deterministic-planner"
    path: str = "fallback"
    attempts: int = 0
    commentary: str | None = None
    warning: str | None = None
    timings: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "answer": self.answer,
            "sql": self.sql,
            "columns": self.columns,
            "rows": self.rows,
            "row_count": self.row_count,
            "truncated": self.truncated,
            "chart": self.chart,
            "confidence": round(self.confidence, 2),
            "reasoning": self.reasoning,
            "provider": self.provider,
            "model": self.model,
            "path": self.path,
            "attempts": self.attempts,
            "commentary": self.commentary,
            "warning": self.warning,
            "timings": {key: round(value, 1) for key, value in self.timings.items()},
        }


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------
def _humanise(alias: str) -> str:
    if alias in ALIAS_LABELS:
        return ALIAS_LABELS[alias]
    text = alias.replace("_", " ").strip()
    text = re.sub(r"\bhrs\b", "hours", text)
    return text.lower()


def _format_value(value: Any) -> str:
    if value is None:
        return "no value"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, int):
        return f"{value:,}"
    if isinstance(value, float):
        if value.is_integer():
            return f"{int(value):,}"
        return f"{value:,.2f}"
    return str(value)


METRIC_PHRASES = {
    "resolution_time_hrs": "resolved in {value}h",
    "pending_hrs": "pending {value}h",
    "response_time_hrs": "first response {value}h",
    "customer_rating": "rated {value}/5",
}


def _describe_ticket(columns: list[str], row: list[Any]) -> str:
    """Render one ticket row as 'TKT-001 (High, Escalated, AGT-07, pending 76h)'."""
    data = dict(zip(columns, row))
    ticket_id = data.get("ticket_id")
    parts: list[str] = []
    for field_name in ("priority", "status", "agent_id"):
        value = data.get(field_name)
        if value not in (None, ""):
            parts.append(str(value))
    for metric, template in METRIC_PHRASES.items():
        value = data.get(metric)
        if value is not None:
            parts.append(template.format(value=_format_value(value)))
            break
    return f"{ticket_id} ({', '.join(parts)})" if parts else str(ticket_id)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _compose_answer(result: QueryResult, question: str) -> str:
    """Turn a result set into one grounded sentence (no LLM involved)."""
    if result.row_count == 0:
        return "No tickets matched those criteria."

    if result.is_scalar:
        return f"{_sentence_case(_humanise(result.columns[0]))}: {_format_value(result.scalar())}."

    # A metric paired with its own sample size, e.g. avg_rating + rated_ticket_count
    if (
        result.row_count == 1
        and len(result.columns) == 2
        and result.columns[0] in ALIAS_LABELS
        and _is_number(result.rows[0][0])
    ):
        value, context = result.rows[0]
        return (
            f"{_sentence_case(_humanise(result.columns[0]))}: {_format_value(value)} "
            f"(based on {_format_value(context)} {_humanise(result.columns[1])})."
        )

    # A list of tickets — describe rows, not columns.
    if "ticket_id" in result.columns:
        described = ", ".join(_describe_ticket(result.columns, row) for row in result.rows[:3])
        more = "" if result.row_count <= 3 else f" and {result.row_count - 3} more"
        noun = "ticket" if result.row_count == 1 else "tickets"
        return f"{result.row_count} {noun} matched: {described}{more}."

    if len(result.columns) == 1:
        label = _humanise(result.columns[0])
        values = [_format_value(row[0]) for row in result.rows[:5]]
        if result.row_count == 1:
            return f"{_sentence_case(label)}: {values[0]}."
        more = "" if result.row_count <= 5 else f" (showing the first 5 of {result.row_count})"
        return f"{result.row_count} values returned for {label}{more}: {', '.join(values)}."

    # One row, two columns: a single dimension value with its metric.
    first = result.rows[0]
    dimension = _humanise(result.columns[0])
    metric = _humanise(result.columns[1]) if len(result.columns) > 1 else "value"

    if result.row_count == 1:
        subject = str(first[0])
        question_text = (question or "").lower()
        if _DESC_RE.search(question_text):
            return f"{subject} has the highest {metric} ({_format_value(first[1])})."
        if _ASC_RE.search(question_text):
            return f"{subject} has the lowest {metric} ({_format_value(first[1])})."
        return f"{subject} - {metric}: {_format_value(first[1])}."

    numeric_rows = [row for row in result.rows if _is_number(row[1])]
    if not numeric_rows:
        return f"{result.row_count} {dimension} groups returned."

    highest = max(numeric_rows, key=lambda row: row[1])
    lowest = min(numeric_rows, key=lambda row: row[1])
    return (
        f"{result.row_count} {dimension} groups returned. "
        f"Highest: {_format_value(highest[0])} with {metric} {_format_value(highest[1])}. "
        f"Lowest: {_format_value(lowest[0])} with {metric} {_format_value(lowest[1])}."
    )


def _compact_payload(result: QueryResult, question: str) -> dict[str, Any]:
    """Small, LLM-safe view of the result used for the optional commentary."""
    return {
        "question": question,
        "columns": result.columns,
        "row_count": result.row_count,
        "truncated": result.truncated,
        "scalar": result.scalar() if result.is_scalar else None,
        "sample_rows": result.rows[:10],
    }


def _extract_sql_from_text(text: str) -> str | None:
    """Last-resort extraction when the model ignores the JSON contract."""
    fence = re.search(r"```(?:sql)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    candidate = fence.group(1) if fence else text
    match = re.search(r"(?:SELECT|WITH)\b.*", candidate, flags=re.DOTALL | re.IGNORECASE)
    if not match:
        return None
    return match.group(0).strip()


# ---------------------------------------------------------------------------
# Grounding guard for LLM commentary
# ---------------------------------------------------------------------------
_ID_LIKE = re.compile(r"\b(?:AGT|TKT)-\d+\b")
_DATE_LIKE = re.compile(r"\b\d{4}-\d{2}(?:-\d{2})?\b")
_NUMBER = re.compile(r"-?\d+(?:\.\d+)?")

#: Column -> words that would justify filtering on it. Used to catch a model that
#: silently narrows the question (e.g. adding "created_month = '2024-03'" to a
#: question that never mentioned a time period).
FILTER_HINTS: dict[str, tuple[str, ...]] = {
    "created_month": (
        "month", "january", "february", "march", "april", "may", "june", "july",
        "august", "september", "october", "november", "december", "jan", "feb", "mar",
        "apr", "jun", "jul", "aug", "sep", "oct", "nov", "dec", "quarter", "q1", "q2",
        "q3", "q4", "year", "this", "last", "recent", "quarterly", "monthly",
    ),
    "created_date": (
        "today", "yesterday", "week", "date", "day", "days", "this", "last", "recent",
        "between", "since", "until", "date range",
    ),
    "created_week": ("week", "weekly", "this", "last"),
    "created_dow": ("day", "weekday", "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"),
    "category": ("billing", "technical", "general", "category"),
    "priority": ("critical", "high", "medium", "low", "priority", "urgent"),
    "priority_rank": ("critical", "high", "medium", "low", "priority", "urgent"),
    "agent_id": ("agent", "agt", "owner", "assignee"),
    "status": ("open", "resolved", "escalated", "unresolved", "closed", "status", "pending"),
    "is_resolved": ("resolved", "resolves", "resolution", "closed", "completed"),
    "is_unresolved": ("unresolved", "open", "pending", "backlog", "not resolved", "still open", "waiting"),
    "is_escalated": ("escalated", "escalation"),
    "sla_breached": ("sla", "breach", "24", "overdue"),
    "pending_hrs": ("older", "pending", "waiting", "how long", "age", "old", "stale", "backlog"),
    "age_hrs": ("older", "pending", "waiting", "how long", "age", "old", "stale", "backlog"),
    "customer_rating": ("rating", "rated", "csat", "satisfaction", "star"),
    "response_time_hrs": ("response", "first reply", "reply"),
    "resolution_time_hrs": ("resolution", "resolve", "resolved", "handle time"),
    "issue_summary": ("issue", "summary", "description", "problem", "complaint"),
}


def _unsupported_filters(question: str, sql: str) -> list[str]:
    """Columns used in the WHERE clause that the question gives no reason for."""
    lowered = sql.lower()
    where = re.search(r"\bwhere\b(.*?)(?:\bgroup\s+by\b|\border\s+by\b|\blimit\b|$)", lowered, re.S)
    if not where:
        return []

    clause = where.group(1)
    question_text = question.lower()
    missing: list[str] = []
    for column, hints in FILTER_HINTS.items():
        if not re.search(rf"\b{column}\b", clause):
            continue
        if not any(hint in question_text for hint in hints):
            missing.append(column)
    return missing


def _sentence_case(text: str) -> str:
    """Capitalise the first character only — ``str.capitalize`` would lowercase 'SLA'."""
    return text[:1].upper() + text[1:] if text else text


DESCENDING_WORDS = (
    "slowest", "longest", "highest", "most", "largest", "maximum", "max",
    "top", "biggest", "latest", "worst", "oldest",
)
ASCENDING_WORDS = (
    "fastest", "shortest", "lowest", "least", "fewest", "smallest", "minimum",
    "min", "bottom", "earliest", "newest", "best",
)

# Word-boundary matching matters: a naive substring test finds "lowest" inside
# "slowest" and would disable the check entirely.
_DESC_RE = re.compile(r"\b(" + "|".join(DESCENDING_WORDS) + r")\b")
_ASC_RE = re.compile(r"\b(" + "|".join(ASCENDING_WORDS) + r")\b")


def _direction_mismatch(question: str, sql: str) -> str | None:
    """Catch a sort direction that contradicts the question.

    Asking for the "slowest" category and getting an ascending ORDER BY silently
    returns the fastest one — a plausible-looking, entirely wrong answer. This
    check is cheap and catches the model's most damaging arithmetic-free mistake.
    """
    lowered = sql.lower()
    order = re.search(r"\border\s+by\b[^;]*?\b(asc|desc)\b", lowered)
    if not order:
        return None

    question_text = question.lower()
    actual = order.group(1)
    wants_desc = bool(_DESC_RE.search(question_text))
    wants_asc = bool(_ASC_RE.search(question_text))

    if wants_desc and not wants_asc and actual == "asc":
        return "The question asks for the highest/slowest/most, so the ORDER BY must be DESC."
    if wants_asc and not wants_desc and actual == "desc":
        return "The question asks for the lowest/fastest/least, so the ORDER BY must be ASC."
    return None


def _top_level_words(clause: str) -> set[str]:
    """Lower-cased words in *clause* that sit outside parentheses and literals."""
    words: set[str] = set()
    buffer: list[str] = []
    depth = 0
    quote: str | None = None

    def _flush() -> None:
        if buffer and depth == 0:
            words.add("".join(buffer).lower())
        buffer.clear()

    for char in clause:
        if quote is not None:
            if char == quote:
                quote = None
            continue
        if char in "'\"":
            _flush()
            quote = char
        elif char == "(":
            _flush()
            depth += 1
        elif char == ")":
            _flush()
            depth = max(0, depth - 1)
        elif char.isalnum() or char == "_":
            buffer.append(char)
        else:
            _flush()
    _flush()
    return words


def _ambiguous_boolean_logic(sql: str) -> str | None:
    """Detect a WHERE clause that mixes AND and OR without parentheses.

    SQLite binds AND tighter than OR, so ``a = 1 AND b > 2 OR c IS NULL``
    means ``(a = 1 AND b > 2) OR c IS NULL``. A model that writes that "normally"
    means ``a = 1 AND (b > 2 OR c IS NULL)``, and the resulting count is wrong
    without any visible symptom: every other guard passes.
    """
    match = re.search(
        r"\bwhere\b(.*?)(?:\bgroup\s+by\b|\border\s+by\b|\blimit\b|$)",
        sql.lower(),
        re.S,
    )
    if not match:
        return None
    words = _top_level_words(match.group(1))
    if "and" in words and "or" in words:
        return (
            "The WHERE clause mixes AND and OR without parentheses. SQLite binds AND "
            "tighter than OR, so 'a = 1 AND b > 2 OR c IS NULL' means "
            "'(a = 1 AND b > 2) OR c IS NULL'. Wrap each group in parentheses, e.g. "
            "'a = 1 AND (b > 2 OR b IS NULL)'."
        )
    return None


def _allowed_numbers(result: QueryResult) -> set[float]:
    allowed: set[float] = {float(result.row_count), float(len(result.columns))}
    for row in result.rows:
        for value in row:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                continue
            number = float(value)
            allowed.update({number, round(number, 2), round(number, 1), round(number, 0)})
    return allowed


def _is_grounded(text: str, result: QueryResult) -> bool:
    """True when every figure quoted in the commentary appears in the result set.

    A 3B local model will happily write "9 Critical tickets" for a 34-row result.
    Rather than trusting the prompt, we verify: strip dates and identifiers, then
    require every remaining number to match a value the database actually
    returned (within rounding tolerance). Ungrounded commentary is discarded.
    """
    if not text:
        return False
    stripped = _ID_LIKE.sub(" ", _DATE_LIKE.sub(" ", text))
    # "out of 5" / "/5" is the rating scale, not a measured figure.
    stripped = re.sub(r"\bout\s+of\s+5\b", " ", stripped)
    stripped = re.sub(r"/\s*5\b", " ", stripped)
    allowed = _allowed_numbers(result)
    for token in _NUMBER.findall(stripped):
        try:
            value = float(token.replace(",", ""))
        except ValueError:  # pragma: no cover
            return False
        if any(abs(value - candidate) <= 0.011 for candidate in allowed):
            continue
        return False
    return True


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------
def _validate_question(question: str) -> str:
    cleaned = re.sub(r"\s+", " ", str(question or "")).strip()
    if len(cleaned) < 3:
        raise ValueError("Question is too short — please ask a full question.")
    if len(cleaned) > MAX_QUESTION_CHARS:
        raise ValueError(
            f"Question is too long ({len(cleaned)} chars). Keep it under {MAX_QUESTION_CHARS}."
        )
    return cleaned


def _run_llm_path(
    question: str,
    llm: LLMProvider,
    catalog: Catalog,
    settings: Settings,
    max_rows: int,
    timings: dict[str, float],
) -> tuple[QueryResult, dict[str, Any], int]:
    """Ask the model for SQL, execute it, self-correct once on failure."""
    attempts = 0
    last_error = ""
    failed_sql = ""

    while attempts <= settings.llm_self_correct_attempts:
        attempts += 1
        if attempts == 1:
            system = prompts.sql_system_prompt()
            user = prompts.sql_user_prompt(question, catalog)
        else:
            system = prompts.sql_system_prompt()
            user = prompts.sql_repair_prompt(question, failed_sql, last_error, catalog)

        started = time.perf_counter()
        response = llm.generate(system=system, user=user, json_mode=True)
        timings[f"llm_call_{attempts}"] = (time.perf_counter() - started) * 1000
        logger.info(
            "LLM plan attempt %s via %s in %.0f ms", attempts, llm.name, response.latency_ms
        )

        payload = extract_json_object(response.text)
        if payload is None:
            sql = _extract_sql_from_text(response.text)
            if not sql:
                raise QueryError("The model did not return a parsable SQL plan.")
            payload = {"sql": sql, "reasoning": "Recovered SQL from unstructured output.", "chart": "table"}

        sql = payload.get("sql")
        if not sql:
            reason = str(payload.get("reasoning") or "The model judged this out of scope.")
            raise QueryError(f"Unanswerable from this dataset: {reason}")

        try:
            unsupported = _unsupported_filters(question, str(sql))
            if unsupported:
                raise QueryError(
                    "The query filters on "
                    + ", ".join(unsupported)
                    + " but the question never asks for that restriction. Remove the unsupported "
                    "condition(s) and answer the question as written."
                )

            mismatch = _direction_mismatch(question, str(sql))
            if mismatch:
                raise QueryError(f"The sort direction is wrong. {mismatch}")

            ambiguous = _ambiguous_boolean_logic(str(sql))
            if ambiguous:
                raise QueryError(f"The WHERE logic is ambiguous. {ambiguous}")

            started = time.perf_counter()
            result = execute_sql(str(sql), max_rows=max_rows, settings=settings)
            timings["sql_execution"] = (time.perf_counter() - started) * 1000
            return result, payload, attempts
        except QueryError as exc:
            failed_sql = str(sql)
            last_error = str(exc)
            logger.warning("Attempt %s produced invalid SQL: %s", attempts, exc)
            if attempts > settings.llm_self_correct_attempts:
                raise

    raise QueryError(last_error or "SQL generation failed.")


def answer_question(
    question: str,
    max_rows: int | None = None,
    settings: Settings | None = None,
    llm: LLMProvider | None = None,
    use_llm: bool = True,
) -> NLQueryResult:
    """Answer a natural-language question about the ticket data."""
    settings = settings or get_settings()
    cleaned = _validate_question(question)
    max_rows = max_rows or settings.max_result_rows
    timings: dict[str, float] = {}
    warnings: list[str] = []

    started_total = time.perf_counter()
    catalog = get_catalog()

    provider = llm if (llm is not None) else (get_llm(settings) if use_llm else None)

    result: QueryResult | None = None
    payload: dict[str, Any] = {}
    attempts = 0
    path = "fallback"

    if provider is not None:
        try:
            result, payload, attempts = _run_llm_path(
                cleaned, provider, catalog, settings, max_rows, timings
            )
            path = "llm"
        except LLMError as exc:
            logger.warning("LLM unavailable mid-request: %s", exc)
            warnings.append(f"LLM call failed ({exc}); answered with the deterministic planner.")
        except QueryError as exc:
            logger.warning("LLM path exhausted: %s", exc)
            warnings.append(
                f"The LLM could not produce a valid query ({exc}); used the deterministic planner."
            )
    else:
        warnings.append("No LLM backend reachable — answered with the deterministic planner.")

    if result is None:
        planned: PlannedQuery | None = deterministic_plan(cleaned, catalog)
        if planned is None or planned.confidence < MIN_CONFIDENCE:
            raise QueryError(
                "I could not map that question onto the ticket data. Try rephrasing it around "
                "counts, averages, agents, categories, priorities, statuses or time windows."
            )
        started = time.perf_counter()
        result = execute_sql(planned.sql, max_rows=max_rows, settings=settings)
        timings["sql_execution"] = (time.perf_counter() - started) * 1000
        payload = planned.to_dict()
        path = "fallback"

    answer = _compose_answer(result, cleaned)

    confidence = 0.55
    if path == "llm":
        confidence = 0.85 if attempts == 1 else 0.7
    else:
        confidence = float(payload.get("confidence") or 0.55)

    if result.truncated:
        warnings.append(
            f"Result truncated to {max_rows} rows. Refine the question or raise MAX_RESULT_ROWS."
        )

    commentary = None
    if provider is not None and settings.enable_llm_commentary and result.row_count > 1:
        try:
            started = time.perf_counter()
            response = provider.generate(
                system=prompts.commentary_system_prompt(),
                user=prompts.commentary_user_prompt(cleaned, _compact_payload(result, cleaned)),
                temperature=0.2,
                max_tokens=160,
            )
            timings["commentary"] = (time.perf_counter() - started) * 1000
            candidate = response.text.strip()
            if candidate and _is_grounded(candidate, result):
                commentary = candidate
            elif candidate:
                logger.warning("Discarded ungrounded commentary: %s", candidate[:160])
                warnings.append(
                    "The model's narrative contained figures absent from the result set, "
                    "so it was discarded. The answer above is computed directly from the data."
                )
        except Exception as exc:  # commentary must never break the answer
            logger.warning("Commentary generation failed: %s", exc)

    timings["total"] = (time.perf_counter() - started_total) * 1000

    return NLQueryResult(
        question=cleaned,
        answer=answer,
        sql=result.sql,
        columns=result.columns,
        rows=result.rows,
        row_count=result.row_count,
        truncated=result.truncated,
        chart=str(payload.get("chart") or "table"),
        confidence=confidence,
        reasoning=str(payload.get("reasoning") or ""),
        provider=provider.name if provider is not None else "none",
        model=provider.model if provider is not None else "deterministic-planner",
        path=path,
        attempts=attempts,
        commentary=commentary,
        warning=" ".join(warnings) or None,
        timings=timings,
    )


# ---------------------------------------------------------------------------
# Convenience: anomaly questions routed to the anomaly engine
# ---------------------------------------------------------------------------
ANOMALY_INTENT = re.compile(
    r"\b(anomal\w*|outlier\w*|unusual|abnormal\w*|suspicious|anything\s+wrong|red\s+flag)\b",
    re.IGNORECASE,
)


def looks_like_anomaly_question(question: str) -> bool:
    """True when the question is really a request for the anomaly report."""
    return bool(ANOMALY_INTENT.search(question or ""))


def anomaly_answer(question: str, settings: Settings | None = None, llm: LLMProvider | None = None) -> NLQueryResult:
    """Answer an anomaly question from the deterministic engine, not from SQL."""
    settings = settings or get_settings()
    cleaned = _validate_question(question)
    started = time.perf_counter()

    report = anomaly_engine.detect(settings=settings).to_dict()
    summary = report["summary"]
    by_detector = summary.get("by_detector", {})

    if summary["total_anomalies"] == 0:
        answer = "No anomalies were flagged by any detector."
    else:
        parts = [
            f"{summary['total_anomalies']} anomaly group(s) across "
            f"{summary['tickets_affected']} tickets",
            f"highest severity: {summary['highest_severity']}",
        ]
        detail = ", ".join(f"{name.replace('_', ' ')} x{count}" for name, count in by_detector.items())
        answer = "; ".join(parts) + f". Detection breakdown: {detail}."

    narration = anomaly_engine.narrate(report, llm) if llm is not None else None
    timings = {"total": (time.perf_counter() - started) * 1000}

    rows = [
        [a["severity"], a["detector"], a["title"], a["affected_count"]]
        for a in report["anomalies"]
    ]

    return NLQueryResult(
        question=cleaned,
        answer=answer,
        sql=None,
        columns=["severity", "detector", "title", "affected_count"],
        rows=rows,
        row_count=len(rows),
        chart="table",
        confidence=0.9,
        reasoning="Routed to the deterministic anomaly engine (statistical + rule-based detectors).",
        provider=llm.name if llm is not None else "none",
        model=llm.model if llm is not None else "deterministic-detectors",
        path="anomaly_engine",
        attempts=1,
        commentary=narration,
        warning=None if llm is not None else "No LLM backend — deterministic detectors only.",
        timings=timings,
    )
