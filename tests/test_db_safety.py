"""Security tests for the read-only SQL layer.

The LLM writes the SQL, so these are the tests that matter most: nothing it emits
may write, attach, escape the allow-list, or run unbounded.
"""

from __future__ import annotations

import sqlite3

import pytest

from src.db import QueryError, execute_sql, strip_code_fences, validate_sql

MALICIOUS = [
    "DROP TABLE tickets",
    "DELETE FROM tickets",
    "UPDATE tickets SET status = 'Resolved'",
    "INSERT INTO tickets (ticket_id) VALUES ('x')",
    "CREATE TABLE evil (id INTEGER)",
    "SELECT 1; DROP TABLE tickets",
    "SELECT * FROM tickets; DELETE FROM tickets",
    "PRAGMA writable_schema = ON",
    "ATTACH DATABASE 'evil.db' AS evil",
    "SELECT * FROM sqlite_master",
    "SELECT load_extension('x')",
    "SELECT 1 -- comment injection",
    "/* block comment */ SELECT 1",
    "WITH x AS (SELECT 1) DELETE FROM tickets",
    "",
    "   ",
]


@pytest.mark.parametrize("statement", MALICIOUS)
def test_validation_rejects_dangerous_sql(statement):
    with pytest.raises(QueryError):
        validate_sql(statement)


def test_validation_accepts_plain_select():
    assert validate_sql("SELECT COUNT(*) FROM tickets").startswith("SELECT")
    assert validate_sql("select count(*) from tickets;") .endswith("tickets")


def test_validation_accepts_cte():
    sql = "WITH t AS (SELECT status FROM tickets) SELECT status, COUNT(*) FROM t GROUP BY status"
    assert validate_sql(sql).startswith("WITH")


def test_string_literals_do_not_trigger_keyword_scan():
    # 'update' appears inside a literal, not as a statement keyword.
    sql = "SELECT issue_summary FROM tickets WHERE issue_summary = 'System login failure after update'"
    assert validate_sql(sql)


def test_code_fences_are_stripped():
    assert strip_code_fences("```sql\nSELECT 1\n```") == "SELECT 1"


def test_authorizer_blocks_writes_even_if_validation_is_bypassed():
    """Second layer: the SQLite authorizer itself refuses anything but reads."""
    from src.db import _connect_readonly

    settings_query = "file:{}?mode=ro".format
    conn = _connect_readonly(__import__("src.config", fromlist=["get_settings"]).get_settings().db_path)
    try:
        with pytest.raises(sqlite3.DatabaseError):
            conn.execute("CREATE TABLE hacked (id INTEGER)")
        with pytest.raises(sqlite3.DatabaseError):
            conn.execute("DELETE FROM tickets")
        # reads still work
        assert conn.execute("SELECT COUNT(*) FROM tickets").fetchone()[0] == 500
    finally:
        conn.close()


def test_row_cap_is_enforced():
    result = execute_sql("SELECT * FROM tickets", max_rows=7)
    assert result.row_count == 7
    assert result.truncated is True


def test_scalar_helper():
    result = execute_sql("SELECT COUNT(*) AS n FROM tickets")
    assert result.is_scalar
    assert result.scalar() == 500


def test_parameters_are_bound_not_interpolated():
    result = execute_sql(
        "SELECT COUNT(*) FROM tickets WHERE status = ?", params=["Open"], max_rows=1
    )
    assert 0 < result.scalar() < 500
