"""The deterministic planner must handle the five sample queries in the brief."""

from __future__ import annotations

import pytest

from src.fallback_planner import plan
from src.nl_query import answer_question


def sql_for(question: str) -> str:
    planned = plan(question)
    assert planned is not None, f"planner returned nothing for: {question}"
    return planned.sql.lower()


def test_sample_query_1_open_tickets():
    sql = sql_for("How many tickets are currently open?")
    assert "count(*)" in sql
    assert "status = 'open'" in sql


def test_sample_query_2_top_agent_this_month():
    sql = sql_for("Which agent resolved the most tickets this month?")
    assert "group by agent_id" in sql
    assert "created_month" in sql
    assert "order by" in sql and "desc" in sql
    assert sql.strip().endswith("limit 1")


def test_sample_query_3_critical_not_resolved_in_12h():
    sql = sql_for("Show me all Critical tickets not resolved within 12 hours.")
    assert "priority = 'critical'" in sql
    assert "resolution_time_hrs" in sql
    assert "12" in sql


def test_sample_query_4_avg_rating_by_category():
    sql = sql_for("What is the average customer rating for Technical category tickets?")
    assert "avg(customer_rating)" in sql
    assert "category = 'technical'" in sql
    # a filtered category must not also be grouped by
    assert "group by" not in sql


def test_sample_query_5_anomaly_week():
    planned = plan("Are there any anomalies in resolution times this week?")
    assert planned is not None
    assert planned.intent == "anomaly"
    lowered = planned.sql.lower()
    assert "resolution_time_hrs" in lowered
    assert "order by resolution_time_hrs desc" in lowered


def test_ranking_direction_is_respected():
    lowest = plan("Which agent has the lowest average customer rating?")
    highest = plan("Which agent has the highest average customer rating?")
    assert "asc" in lowest.sql.lower()
    assert "desc" in highest.sql.lower()


def test_unresolved_synonym_maps_to_flag():
    sql = sql_for("How many unresolved high priority tickets are there?")
    assert "is_unresolved = 1" in sql
    assert "priority = 'high'" in sql


def test_out_of_scope_question_returns_none():
    assert plan("zzzz qqqq") is None
    assert plan("") is None


def test_literals_never_come_from_user_text():
    """Even hostile input must not reach the SQL string."""
    planned = plan("show me tickets where status = 'open'; drop table tickets --")
    if planned is not None:
        assert "drop" not in planned.sql.lower()


def test_end_to_end_answers_without_llm():
    result = answer_question("How many tickets are currently open?", use_llm=False)
    assert result.path == "fallback"
    assert result.row_count == 1
    assert "111" in result.answer
    assert result.sql is not None


def test_answer_formats_rankings_readably():
    result = answer_question("Which agent resolved the most tickets this month?", use_llm=False)
    assert result.row_count == 1
    assert "AGT-" in result.answer


def test_blank_question_is_rejected():
    with pytest.raises(ValueError):
        answer_question("  ", use_llm=False)
