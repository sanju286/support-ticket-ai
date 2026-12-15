"""Read-only SQL execution layer.

The LLM writes SQL, so the database handle must assume the SQL is hostile. Four
independent layers of defence are applied:

1. **Static validation** — exactly one statement, must start with ``SELECT`` or
   ``WITH``, no DDL/DML keywords, no comment or statement chaining.
2. **Read-only connection** — ``file:...?mode=ro`` plus ``PRAGMA query_only``.
3. **SQLite authorizer** — the engine itself refuses any action that is not a
   plain read of ``tickets`` / ``_meta``, so a validation bypass still cannot
   mutate or exfiltrate anything.
4. **Resource caps** — a wall-clock guard via ``set_progress_handler`` and a hard
   row ceiling on the cursor.

The result object is JSON-serialisable and carries timing/truncation metadata so
the API can be honest about what it returned.
"""

from __future__ import annotations

import logging
import re
import sqlite3
import time
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from .config import Settings, get_settings
from .ingest import META_TABLE, TABLE, ensure_database, read_meta

logger = logging.getLogger(__name__)

ALLOWED_TABLES = {TABLE, META_TABLE}

#: Keywords that must never appear outside a string literal.
FORBIDDEN_KEYWORDS = (
    "insert",
    "update",
    "delete",
    "drop",
    "alter",
    "create",
    "replace",
    "truncate",
    "attach",
    "detach",
    "pragma",
    "vacuum",
    "reindex",
    "grant",
    "revoke",
    "load_extension",
    "writefile",
    "readfile",
)

ALLOWED_ACTIONS = {
    sqlite3.SQLITE_SELECT,
    sqlite3.SQLITE_READ,
    sqlite3.SQLITE_FUNCTION,
    getattr(sqlite3, "SQLITE_RECURSIVE", 33),
}


class QueryError(ValueError):
    """Raised when generated SQL is rejected or fails to execute."""


@dataclass
class QueryResult:
    columns: list[str] = field(default_factory=list)
    rows: list[list[Any]] = field(default_factory=list)
    row_count: int = 0
    truncated: bool = False
    elapsed_ms: float = 0.0
    sql: str = ""

    @property
    def is_scalar(self) -> bool:
        return len(self.columns) == 1 and self.row_count == 1

    @property
    def is_empty(self) -> bool:
        return self.row_count == 0

    def scalar(self) -> Any:
        """Return the single cell of a 1x1 result, else ``None``."""
        return self.rows[0][0] if self.is_scalar else None

    def as_dicts(self) -> list[dict[str, Any]]:
        return [dict(zip(self.columns, row)) for row in self.rows]

    def to_dict(self) -> dict[str, Any]:
        return {
            "columns": self.columns,
            "rows": self.rows,
            "row_count": self.row_count,
            "truncated": self.truncated,
            "elapsed_ms": round(self.elapsed_ms, 2),
            "sql": self.sql,
        }


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
def strip_code_fences(sql: str) -> str:
    """Remove ```sql ... ``` wrappers an LLM loves to add."""
    text = sql.strip()
    fence = re.match(r"^```[a-zA-Z0-9_-]*\s*(.*?)\s*```$", text, flags=re.DOTALL)
    if fence:
        return fence.group(1).strip()
    return text.strip()


def _strip_literals(sql: str) -> str:
    """Blank out single/double-quoted literals so keyword scans see only code."""
    return re.sub(r"('([^']|'')*')|(\"([^\"]|\"\")*\")", "''", sql)


def validate_sql(sql: str) -> str:
    """Validate and normalise a SELECT statement. Raises :class:`QueryError`."""
    if not sql or not str(sql).strip():
        raise QueryError("Empty SQL statement.")

    cleaned = strip_code_fences(str(sql))
    cleaned = cleaned.strip().rstrip(";").strip()
    if not cleaned:
        raise QueryError("Empty SQL statement.")

    code_only = _strip_literals(cleaned)

    if "--" in code_only or "/*" in code_only:
        raise QueryError("SQL comments are not allowed.")

    # A semicolon outside literals means multiple statements.
    if ";" in code_only:
        raise QueryError("Only a single SQL statement is allowed.")

    lowered = code_only.lower().lstrip()
    if not (lowered.startswith("select") or lowered.startswith("with")):
        raise QueryError("Only SELECT queries are allowed.")

    for keyword in FORBIDDEN_KEYWORDS:
        if re.search(rf"\b{keyword}\b", lowered):
            raise QueryError(f"Forbidden keyword detected: {keyword.upper()}")

    # Reject references to tables outside the allow-list (best-effort; the
    # SQLite authorizer is the authoritative check). CTE aliases count as
    # valid table names.
    cte_names = {
        match.group(1).lower()
        for match in re.finditer(r"\b(?:with|,)\s+([a-zA-Z_]\w*)\s+as\s*\(", lowered)
    }
    for match in re.finditer(r"\b(?:from|join)\s+([a-zA-Z_][\w]*)", lowered):
        name = match.group(1)
        if name not in ALLOWED_TABLES and name not in cte_names:
            raise QueryError(f"Unknown table referenced: {name}")

    return cleaned


# ---------------------------------------------------------------------------
# Execution
# ---------------------------------------------------------------------------
def _connect_readonly(db_path: Path, restrict: bool = True) -> sqlite3.Connection:
    """Open a read-only handle. ``restrict`` installs the statement authorizer."""
    uri = f"file:{db_path.as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=5.0, check_same_thread=False)
    conn.row_factory = None

    try:
        conn.execute("PRAGMA query_only = ON")
    except sqlite3.Error:  # pragma: no cover - older SQLite builds
        pass

    if not restrict:
        return conn

    allowlist = tuple(t.lower() for t in ALLOWED_TABLES)

    def authorizer(
        action: int,
        arg1: str | None,
        arg2: str | None,
        dbname: str | None,
        trigger: str | None,
    ) -> int:
        if action not in ALLOWED_ACTIONS:
            return sqlite3.SQLITE_DENY
        if action == sqlite3.SQLITE_READ and (arg1 or "").lower() not in allowlist:
            return sqlite3.SQLITE_DENY
        if action == sqlite3.SQLITE_FUNCTION and (arg2 or "").lower() == "load_extension":
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK

    conn.set_authorizer(authorizer)
    return conn


def _install_deadline(conn: sqlite3.Connection, seconds: float) -> None:
    """Abort a query that runs longer than ``seconds`` (SQLite has no timeout)."""
    deadline = time.monotonic() + max(0.1, seconds)

    def check() -> int:
        return 1 if time.monotonic() > deadline else 0

    conn.set_progress_handler(check, 2000)


def execute_sql(
    sql: str,
    max_rows: int | None = None,
    settings: Settings | None = None,
    timeout_s: float | None = None,
    params: Sequence[Any] | None = None,
) -> QueryResult:
    """Validate, then execute a single SELECT with hard limits applied."""
    settings = settings or get_settings()
    max_rows = max_rows or settings.max_result_rows
    timeout_s = timeout_s or settings.query_timeout_s

    validated = validate_sql(sql)
    db_path = Path(settings.db_path)
    if not db_path.exists():
        ensure_database()

    started = time.perf_counter()
    with closing(_connect_readonly(db_path)) as conn:
        _install_deadline(conn, timeout_s)
        try:
            cursor = conn.execute(validated, tuple(params) if params else ())
        except sqlite3.DatabaseError as exc:
            raise QueryError(f"SQL execution failed: {exc}") from exc

        columns = [description[0] for description in cursor.description or []]
        raw_rows = cursor.fetchmany(max_rows + 1)
        truncated = len(raw_rows) > max_rows
        rows = [list(row) for row in raw_rows[:max_rows]]

    elapsed_ms = (time.perf_counter() - started) * 1000
    logger.debug("Query executed in %.1f ms (%s rows): %s", elapsed_ms, len(rows), validated)

    return QueryResult(
        columns=columns,
        rows=rows,
        row_count=len(rows),
        truncated=truncated,
        elapsed_ms=elapsed_ms,
        sql=validated,
    )


# ---------------------------------------------------------------------------
# Schema / metadata helpers
# ---------------------------------------------------------------------------
def table_schema(db_path: Path | None = None) -> list[dict[str, str]]:
    """Return ``[{name, type}]`` for the ``tickets`` table."""
    settings = get_settings()
    db_path = Path(db_path) if db_path is not None else settings.db_path
    if not db_path.exists():
        return []
    with closing(_connect_readonly(db_path, restrict=False)) as conn:
        rows = conn.execute(f"PRAGMA table_info({TABLE})").fetchall()
    return [{"name": row[1], "type": row[2]} for row in rows]


def dataset_meta(db_path: Path | None = None) -> dict[str, Any]:
    """Meta table + row count + integrity status, for /health and /schema."""
    settings = get_settings()
    db_path = Path(db_path) if db_path is not None else settings.db_path
    meta = read_meta(db_path)
    status = "ok"
    row_count = 0
    if not db_path.exists():
        status = "missing"
    else:
        try:
            with closing(_connect_readonly(db_path)) as conn:
                row_count = int(conn.execute(f"SELECT COUNT(*) FROM {TABLE}").fetchone()[0])
        except sqlite3.Error as exc:
            status = f"error: {exc}"
    return {
        "database": str(db_path),
        "status": status,
        "row_count": row_count,
        "as_of": meta.get("as_of"),
        "ingested_at": meta.get("ingested_at"),
        "schema_version": meta.get("schema_version"),
        "source_file": meta.get("source_file"),
    }


def sample_rows(limit: int = 3, db_path: Path | None = None) -> list[dict[str, Any]]:
    """A few rows, used as prompt context for the LLM."""
    result = execute_sql(
        f"SELECT * FROM {TABLE} ORDER BY created_at DESC LIMIT {int(limit)}",
        max_rows=limit,
        settings=None,
    )
    return result.as_dicts()
