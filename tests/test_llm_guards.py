"""Unit tests for the LLM-output guards.

These three checks are what turn a 3B local model from "demo" into "trustworthy":
  * unsupported filters   — the model must not narrow a question silently
  * sort direction        — "slowest" must not come back as the fastest
  * numeric grounding     — commentary may not quote figures absent from the rows
"""

from __future__ import annotations

from src.db import QueryResult
from src.nl_query import (
    _direction_mismatch,
    _is_grounded,
    _unsupported_filters,
    _is_grounded as grounded,
)


class TestUnsupportedFilters:
    def test_flags_invented_month_filter(self):
        sql = (
            "SELECT COUNT(*) FROM tickets WHERE priority_rank >= 3 "
            "AND is_unresolved = 1 AND created_month = '2024-03'"
        )
        assert _unsupported_filters(
            "How many unresolved High or Critical tickets are older than 24 hours?", sql
        ) == ["created_month"]

    def test_allows_a_filter_the_question_asked_for(self):
        sql = "SELECT COUNT(*) FROM tickets WHERE created_month = '2024-03'"
        assert _unsupported_filters("How many tickets this month?", sql) == []

    def test_no_where_clause_is_always_supported(self):
        sql = "SELECT agent_id, COUNT(*) FROM tickets GROUP BY agent_id"
        assert _unsupported_filters("Which agent resolved the most tickets?", sql) == []

    def test_category_filter_requires_a_category_word(self):
        sql = "SELECT AVG(customer_rating) FROM tickets WHERE category = 'Technical'"
        assert _unsupported_filters("Average rating", sql) == ["category"]
        assert _unsupported_filters("Average rating for Technical tickets", sql) == []


class TestDirectionMismatch:
    def test_slowest_requires_desc(self):
        sql = "SELECT category, AVG(response_time_hrs) FROM tickets GROUP BY category ORDER BY 2 ASC LIMIT 1"
        assert _direction_mismatch("Which category has the slowest response time?", sql)

    def test_lowest_requires_asc(self):
        sql = "SELECT agent_id, AVG(customer_rating) FROM tickets GROUP BY agent_id ORDER BY 2 DESC LIMIT 1"
        assert _direction_mismatch("Which agent has the lowest rating?", sql)

    def test_correct_direction_passes(self):
        ok_asc = "SELECT agent_id FROM tickets GROUP BY agent_id ORDER BY AVG(customer_rating) ASC LIMIT 1"
        ok_desc = "SELECT agent_id FROM tickets GROUP BY agent_id ORDER BY COUNT(*) DESC LIMIT 1"
        assert _direction_mismatch("Which agent has the lowest rating?", ok_asc) is None
        assert _direction_mismatch("Which agent resolved the most tickets?", ok_desc) is None

    def test_no_order_by_is_ignored(self):
        assert _direction_mismatch("Which agent has the lowest rating?", "SELECT 1 FROM tickets") is None


class TestNumericGrounding:
    def build(self, values):
        return QueryResult(
            columns=["a", "b"], rows=values, row_count=len(values), sql="SELECT 1"
        )

    def test_id_like_numbers_still_get_checked(self):
        # 1 and 2 are real returned values, so mentioning them is fine; the point
        # of the test is that a row count of 2 does not license any other figure.
        result = self.build([[1, 16], [2, 12]])
        assert _is_grounded("Agent 1 leads with 16 tickets; the next has 12.", result)
        assert not _is_grounded("Agent 1 leads with 16 tickets across 47 rows.", result)

    def test_exact_numbers_pass(self):
        result = self.build([["AGT-01", 16], ["AGT-02", 12]])
        assert grounded("AGT-01 leads with 16 resolved tickets, ahead of AGT-02 on 12.", result)

    def test_invented_number_is_rejected(self):
        result = self.build([["AGT-01", 16], ["AGT-02", 12]])
        assert not grounded("AGT-01 resolved 9 tickets.", result)

    def test_rounding_is_tolerated(self):
        result = self.build([["avg", 3.746]])
        assert grounded("The average is 3.75 out of 5.", result)

    def test_dates_and_ids_are_ignored(self):
        result = self.build([["TKT-001", 4.0]])
        assert grounded("TKT-001 (2024-03-30) scored 4.", result)
