"""Prompt construction.

Kept in one place so prompt behaviour can be reviewed, versioned and unit-tested
independently of transport. Principles applied:

* **Contract over vibes** — the model must answer with a single JSON object
  (``sql``, ``reasoning``, ``chart``); parsing is therefore deterministic.
* **Ground every literal** — schema, distinct values and the date anchor are
  injected from the live database, never hard-coded.
* **Few-shot beats instruction** — five worked examples (including the awkward
  "not resolved within 12 hours" case) do more than another paragraph of rules.
* **One repair attempt** — on SQL failure the model sees its own query, the
  SQLite error and the rule it broke, then re-writes once.
"""

from __future__ import annotations

from typing import Any

from .schema import Catalog, get_catalog, render_schema, render_time_context

PROMPT_VERSION = "1.2.0"

# ---------------------------------------------------------------------------
# SQL generation
# ---------------------------------------------------------------------------
SQL_SYSTEM_PROMPT = """You are a senior analytics engineer embedded in a customer-support operations team.
Your job: translate a business question into ONE valid SQLite SELECT statement and answer in JSON.

RULES
1. Output a single JSON object with exactly these keys:
   {"sql": "<one SELECT statement>", "reasoning": "<one short sentence>", "chart": "<bar|line|kpi|table>"}
2. Use only the table `tickets` and only columns listed in the schema. Never invent columns.
3. Generate exactly one statement. It must start with SELECT or WITH. No DML, no DDL, no PRAGMA, no comments, no semicolons except a single optional trailing one.
4. Quote all string literals with single quotes. Use the exact literal spellings from `distinct values` (case-sensitive: 'Billing', 'Critical', 'Resolved', ...).
5. Prefer the precomputed helper columns: use is_resolved / is_unresolved instead of comparing status strings; use pending_hrs instead of date arithmetic on unresolved tickets; use created_month for monthly grouping; use priority_rank for range comparisons.
6. Cast dates with string comparison: created_month = '2024-03', created_date BETWEEN '2024-03-25' AND '2024-03-31'. Never call date('now') or use today's real date.
7. Always give every aggregate a readable alias, e.g. COUNT(*) AS ticket_count, ROUND(AVG(customer_rating), 2) AS avg_rating.
8. Use ROUND(AVG(x), 2) for averages. AVG ignores NULLs automatically — that is the desired behaviour for customer_rating and resolution_time_hrs.
9. When a question asks for a *ranking* ("which agent has the lowest average rating"), GROUP BY that dimension, ORDER BY the metric, and LIMIT 1. When it asks to *show* a ranking, ORDER BY and LIMIT 10.
10. A "list/show/which tickets" question should SELECT identifiers plus the relevant evidence columns, and add LIMIT 200.
11. If the question cannot be answered from the data, return {"sql": null, "reasoning": "<why>", "chart": "none"}.
12. Never write placeholder text, ellipses or multiple options in the sql field.
13. Add ONLY the filters the question asks for. Do not invent a WHERE condition, a GROUP BY or an ORDER BY that the question does not require. "Which agent has the lowest average rating?" is a whole-table aggregation — no category, priority or status filter belongs in it.
14. "Show me …" means list rows; "how many" means COUNT; "which/what …" with a superlative means ORDER BY … LIMIT 1.
15. Sort direction: slowest / longest / highest / most / worst / largest → ORDER BY … DESC. fastest / shortest / lowest / least / fewest / smallest → ORDER BY … ASC.
16. When a WHERE mixes AND and OR, wrap every group in parentheses. SQLite binds AND tighter than OR, so "a AND b OR c" means "(a AND b) OR c"; write "a AND (b OR c)" instead.
"""


FEW_SHOT: tuple[tuple[str, str, str], ...] = (
    (
        "How many tickets are currently open?",
        "SELECT COUNT(*) AS open_ticket_count FROM tickets WHERE status = 'Open'",
        "kpi",
    ),
    (
        "Which agent resolved the most tickets this month?",
        "SELECT agent_id, COUNT(*) AS resolved_tickets "
        "FROM tickets WHERE is_resolved = 1 AND created_month = '2024-03' "
        "GROUP BY agent_id ORDER BY resolved_tickets DESC, agent_id ASC LIMIT 1",
        "bar",
    ),
    (
        "Show me all Critical tickets not resolved within 12 hours.",
        "SELECT ticket_id, created_at, status, agent_id, resolution_time_hrs, pending_hrs "
        "FROM tickets WHERE priority = 'Critical' "
        "AND (resolution_time_hrs IS NULL OR resolution_time_hrs > 12) "
        "ORDER BY resolution_time_hrs DESC LIMIT 200",
        "table",
    ),
    (
        "What is the average customer rating for Technical category tickets?",
        "SELECT ROUND(AVG(customer_rating), 2) AS avg_rating, COUNT(customer_rating) AS rated_ticket_count "
        "FROM tickets WHERE category = 'Technical'",
        "kpi",
    ),
    (
        "Are there any anomalies in resolution times this week?",
        "SELECT ticket_id, created_at, category, priority, agent_id, resolution_time_hrs "
        "FROM tickets WHERE resolution_time_hrs IS NOT NULL "
        "ORDER BY resolution_time_hrs DESC LIMIT 10",
        "table",
    ),
    (
        "How many unresolved High or Critical tickets are older than 24 hours?",
        "SELECT COUNT(*) AS breached_count FROM tickets WHERE sla_breached = 1",
        "kpi",
    ),
    (
        "Which agent has the lowest average customer rating?",
        "SELECT agent_id, ROUND(AVG(customer_rating), 2) AS avg_rating, COUNT(customer_rating) AS rated_tickets "
        "FROM tickets GROUP BY agent_id HAVING COUNT(customer_rating) >= 5 "
        "ORDER BY avg_rating ASC LIMIT 1",
        "bar",
    ),
    (
        "What percentage of resolved tickets were rated 4 or 5?",
        "SELECT ROUND(100.0 * SUM(CASE WHEN customer_rating >= 4 THEN 1 ELSE 0 END) / COUNT(*), 1) AS pct, "
        "COUNT(*) AS resolved_tickets FROM tickets WHERE is_resolved = 1",
        "kpi",
    ),
)


def sql_system_prompt() -> str:
    return SQL_SYSTEM_PROMPT


def sql_user_prompt(question: str, catalog: Catalog | None = None) -> str:
    """Assemble the full grounding payload for one question."""
    catalog = catalog or get_catalog()

    examples = "\n".join(
        f'Q: {q}\nA: {{"sql": "{sql}", "reasoning": "directly answers the question", "chart": "{chart}"}}'
        for q, sql, chart in FEW_SHOT
    )

    return "\n\n".join(
        [
            render_schema(catalog),
            render_time_context(catalog),
            "WORKED EXAMPLES\n" + examples,
            f"QUESTION\n{question.strip()}",
            "Respond with the JSON object only.",
        ]
    )


def sql_repair_prompt(question: str, failed_sql: str, error: str, catalog: Catalog | None = None) -> str:
    """Feedback prompt for the single self-correction retry."""
    return "\n\n".join(
        [
            render_schema(catalog or get_catalog()),
            render_time_context(),
            f"QUESTION\n{question.strip()}",
            f"Your previous SQL was rejected.\nSQL: {failed_sql}\nError: {error}",
            "Rewrite the query so it works. Same JSON contract, same table and columns. Do not repeat the mistake.",
        ]
    )


# ---------------------------------------------------------------------------
# Answer narration
# ---------------------------------------------------------------------------
COMMENTARY_SYSTEM_PROMPT = """You are a support-operations analyst writing a one-line takeaway for a dashboard.

RULES
1. Use ONLY numbers present in the provided JSON. Never invent, extrapolate or estimate a figure.
2. Never restate raw SQL or column names in snake_case; translate them to plain English.
3. Be specific and quantitative, and mention the comparison or contrast if the data supports one.
4. Maximum 2 sentences, under 45 words. No preamble like "Based on the data".
5. If the result set is empty, say plainly that no records matched and do not speculate why.
"""


def commentary_user_prompt(question: str, payload: dict[str, Any]) -> str:
    return (
        f"QUESTION: {question}\n\n"
        f"RESULT (authoritative):\n{payload}\n\n"
        "Write the takeaway."
    )


def commentary_system_prompt() -> str:
    return COMMENTARY_SYSTEM_PROMPT


# ---------------------------------------------------------------------------
# Anomaly narration
# ---------------------------------------------------------------------------
ANOMALY_SYSTEM_PROMPT = """You are an incident reviewer for a customer-support team.
You are given a JSON list of anomalies that were already detected by deterministic statistics.
Summarise them for an operations manager.

RULES
1. Use only the counts, ids, hours and severities present in the JSON. Do not invent metrics.
2. Lead with the most severe finding and how many tickets it affects.
3. Group related findings; do not list every ticket id.
4. Give 3-5 sentences maximum, then one concrete recommended action on its own line prefixed with "Next action:".
5. Plain prose, no markdown tables, no headings.
"""


def anomaly_narrative_prompt(summary: dict[str, Any]) -> str:
    return f"ANOMALY REPORT (authoritative):\n{summary}\n\nWrite the operations summary."


def anomaly_system_prompt() -> str:
    return ANOMALY_SYSTEM_PROMPT
