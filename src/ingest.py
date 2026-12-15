"""Data ingestion: raw file -> validated, enriched, queryable SQLite table.

Design notes
------------
* The assessment ships the data as an ``.xlsx`` workbook while the brief
  describes a UTF-8 CSV with slightly different column names. The loader accepts
  both and maps known aliases onto one canonical schema, so the system does not
  break if the evaluator swaps in ``support_tickets.csv``.
* A single flat table (``tickets``) is materialised rather than a normalised
  star schema. The dataset is a static 500-row snapshot, so denormalising removes
  every JOIN from the LLM's job — which measurably improves text-to-SQL accuracy.
* Derived columns (``age_hrs``, ``sla_breached``, ``priority_rank`` ...) are
  precomputed so the model never has to reason about date arithmetic or CASE
  expressions it is bad at.
* The whole ingest is idempotent and fingerprint-driven: rebuilding is skipped
  when the source file and schema version are unchanged.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import sqlite3
from contextlib import closing
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

from .config import DATA_DIR, Settings, get_settings

logger = logging.getLogger(__name__)

SCHEMA_VERSION = "1.0.0"
TABLE = "tickets"
META_TABLE = "_meta"

#: Canonical column name -> accepted aliases (normalised, lower snake_case).
COLUMN_ALIASES: dict[str, tuple[str, ...]] = {
    "ticket_id": ("ticket_id", "id", "ticket", "ticketid", "ticket_no", "ticket_number"),
    "created_at": ("created_at", "created", "created_date", "timestamp", "date", "opened_at"),
    "category": ("category", "type", "issue_category", "ticket_category"),
    "priority": ("priority", "urgency", "severity", "priority_level"),
    "status": ("status", "state", "ticket_status"),
    "response_time_hrs": (
        "response_time_hrs",
        "resp_time_hrs",
        "response_time",
        "response_time_hours",
        "first_response_hrs",
        "first_response_time_hrs",
    ),
    "resolution_time_hrs": (
        "resolution_time_hrs",
        "resol_time_hrs",
        "resolution_time",
        "resolution_time_hours",
        "resolve_time_hrs",
        "handle_time_hrs",
    ),
    "agent_id": ("agent_id", "agent", "assignee", "owner", "agentid"),
    "customer_rating": (
        "customer_rating",
        "cust_rating",
        "rating",
        "csat",
        "satisfaction",
        "customer_satisfaction",
    ),
    "issue_summary": ("issue_summary", "summary", "issue", "description", "subject", "issue_desc"),
}

REQUIRED_COLUMNS: tuple[str, ...] = (
    "ticket_id",
    "created_at",
    "category",
    "priority",
    "status",
    "response_time_hrs",
    "resolution_time_hrs",
    "agent_id",
    "customer_rating",
    "issue_summary",
)

PRIORITY_ORDER = {"low": 1, "medium": 2, "high": 3, "critical": 4}
STATUS_RESOLVED = "resolved"


# ---------------------------------------------------------------------------
# Results / reporting
# ---------------------------------------------------------------------------
@dataclass
class DataQualityIssue:
    check: str
    severity: str  # info | warning | error
    count: int
    detail: str


@dataclass
class IngestReport:
    source: str
    rows_in: int
    rows_out: int
    columns: list[str]
    as_of: str
    issues: list[DataQualityIssue] = field(default_factory=list)
    derived_columns: list[str] = field(default_factory=list)
    duration_ms: float = 0.0
    rebuilt: bool = True

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["issues"] = [asdict(i) for i in self.issues]
        return payload


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _normalise(name: str) -> str:
    """'Response Time (Hrs)' -> 'response_time_hrs'."""
    name = str(name).strip().lower()
    name = re.sub(r"[%()\[\]{}]", "", name)
    name = re.sub(r"[\s\-\/\.]+", "_", name)
    return re.sub(r"_+", "_", name).strip("_")


def _canonicalise_columns(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Rename incoming columns onto the canonical schema, dropping unknown ones."""
    lookup: dict[str, str] = {}
    for canonical, aliases in COLUMN_ALIASES.items():
        for alias in aliases:
            lookup[alias] = canonical

    rename: dict[str, str] = {}
    dropped: list[str] = []
    for column in df.columns:
        norm = _normalise(column)
        if norm in lookup:
            target = lookup[norm]
            if target not in rename.values():
                rename[column] = target
            else:
                dropped.append(str(column))
        else:
            dropped.append(str(column))

    df = df.rename(columns=rename)
    if dropped:
        logger.info("Dropped unrecognised source columns: %s", ", ".join(dropped))
    return df, dropped


def _to_numeric(series: pd.Series) -> pd.Series:
    """Coerce to float, tolerating '2.3', '2,3', ' 4 ', '5 hrs', '' and None."""
    if series.dtype.kind in "if":
        return series.astype("float64")
    cleaned = (
        series.astype("string")
        .str.replace(",", ".", regex=False)
        .str.replace(r"[^0-9eE\.\-\+]", "", regex=True)
        .replace({"": None})
    )
    return pd.to_numeric(cleaned, errors="coerce").astype("float64")


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_source(path: Path | None = None) -> pd.DataFrame:
    """Read the raw dataset from CSV, XLSX or XLS.

    For workbooks, every sheet is read and concatenated (the supplied file has a
    single sheet named ``in``). Rows that are entirely blank are dropped.
    """
    settings = get_settings()
    path = Path(path) if path is not None else settings.source_path

    if path.is_dir():
        candidates = sorted(
            [p for p in path.iterdir() if p.suffix.lower() in {".csv", ".xlsx", ".xls"}],
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if not candidates:
            raise FileNotFoundError(f"No .csv/.xlsx/.xls file found in {path}")
        path = candidates[0]

    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at {path}")

    suffix = path.suffix.lower()
    logger.info("Loading dataset from %s", path)

    if suffix in {".csv", ".txt"}:
        df = _read_csv_robustly(path)
    elif suffix in {".xlsx", ".xlsm", ".xls"}:
        sheets = pd.read_excel(path, sheet_name=None)
        frames = []
        for name, frame in sheets.items():
            if frame is None or frame.empty:
                continue
            frame = frame.dropna(how="all")
            if frame.empty:
                continue
            frame = frame.copy()
            frame["__sheet"] = name
            frames.append(frame)
        if not frames:
            raise ValueError(f"Workbook {path} contains no non-empty sheets")
        df = pd.concat(frames, ignore_index=True, sort=False)
        df = df.drop(columns=["__sheet"])
    else:
        raise ValueError(f"Unsupported file type: {suffix}")

    df = df.dropna(how="all").reset_index(drop=True)
    if df.empty:
        raise ValueError(f"Dataset at {path} is empty")
    return df


def _read_csv_robustly(path: Path) -> pd.DataFrame:
    """Try a few encodings/separators; the brief says UTF-8 but be forgiving."""
    last_error: Exception | None = None
    for encoding in ("utf-8", "utf-8-sig", "cp1252", "latin-1"):
        try:
            return pd.read_csv(path, encoding=encoding)
        except UnicodeDecodeError as exc:
            last_error = exc
        except pd.errors.ParserError as exc:
            last_error = exc
            try:
                return pd.read_csv(path, encoding=encoding, sep=None, engine="python")
            except Exception:  # pragma: no cover - exhausted fallbacks
                continue
    raise ValueError(f"Could not parse CSV {path}: {last_error}")


# ---------------------------------------------------------------------------
# Cleaning
# ---------------------------------------------------------------------------
def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, list[DataQualityIssue]]:
    """Type-coerce, validate and de-duplicate. Returns (clean_df, issues)."""
    issues: list[DataQualityIssue] = []
    df, _ = _canonicalise_columns(df)

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            "Dataset is missing required column(s): "
            + ", ".join(missing)
            + f". Found: {', '.join(map(str, df.columns))}"
        )

    df = df[list(REQUIRED_COLUMNS)].copy()

    # --- identifiers and categorical text ---------------------------------
    for column in ("ticket_id", "category", "priority", "status", "agent_id", "issue_summary"):
        df[column] = df[column].astype("string").str.strip()
        df[column] = df[column].replace({"": pd.NA})

    df["priority"] = df["priority"].str.title()
    df["status"] = df["status"].str.title()
    df["category"] = df["category"].str.title()

    # --- timestamps -------------------------------------------------------
    created_raw = df["created_at"]
    if pd.api.types.is_datetime64_any_dtype(created_raw):
        created = pd.to_datetime(created_raw, errors="coerce")
    else:
        created = pd.to_datetime(created_raw.astype("string"), errors="coerce", format="mixed")
    bad_dates = int(created.isna().sum())
    if bad_dates:
        issues.append(
            DataQualityIssue(
                check="created_at_parse",
                severity="error",
                count=bad_dates,
                detail="Rows with an unparseable created_at were dropped.",
            )
        )
    df["created_at"] = created

    # --- numerics ---------------------------------------------------------
    df["response_time_hrs"] = _to_numeric(df["response_time_hrs"])
    df["resolution_time_hrs"] = _to_numeric(df["resolution_time_hrs"])
    df["customer_rating"] = _to_numeric(df["customer_rating"])

    # --- de-duplicate -----------------------------------------------------
    before = len(df)
    df = df.dropna(subset=["ticket_id", "created_at"])
    df = df.drop_duplicates(subset=["ticket_id"], keep="last")
    if len(df) != before:
        issues.append(
            DataQualityIssue(
                check="duplicate_ticket_id",
                severity="warning",
                count=before - len(df),
                detail="Duplicate or missing ticket_id rows removed (last occurrence kept).",
            )
        )

    # --- post-clean validation -------------------------------------------
    def add(check: str, mask: pd.Series, severity: str, detail: str) -> None:
        count = int(mask.fillna(False).sum())
        if count:
            issues.append(DataQualityIssue(check=check, severity=severity, count=count, detail=detail))

    add(
        "negative_times",
        (df["response_time_hrs"] < 0) | (df["resolution_time_hrs"] < 0),
        "error",
        "Negative durations were set to NULL.",
    )
    df.loc[df["response_time_hrs"] < 0, "response_time_hrs"] = pd.NA
    df.loc[df["resolution_time_hrs"] < 0, "resolution_time_hrs"] = pd.NA

    add(
        "rating_out_of_range",
        (df["customer_rating"] < 1) | (df["customer_rating"] > 5),
        "error",
        "Customer ratings outside 1-5 were set to NULL.",
    )
    df.loc[(df["customer_rating"] < 1) | (df["customer_rating"] > 5), "customer_rating"] = pd.NA

    is_resolved = df["status"].str.lower().eq(STATUS_RESOLVED)

    add(
        "resolved_without_resolution_time",
        is_resolved & df["resolution_time_hrs"].isna(),
        "warning",
        "Status is Resolved but resolution_time_hrs is empty.",
    )
    add(
        "unresolved_with_resolution_time",
        (~is_resolved) & df["resolution_time_hrs"].notna(),
        "warning",
        "Status is Open/Escalated but resolution_time_hrs is populated.",
    )
    add(
        "unresolved_with_rating",
        (~is_resolved) & df["customer_rating"].notna(),
        "warning",
        "Unresolved tickets should not carry a customer rating.",
    )
    add(
        "resolved_without_rating",
        is_resolved & df["customer_rating"].isna(),
        "warning",
        "Resolved tickets are missing a customer rating.",
    )
    add(
        "resolution_before_response",
        df["resolution_time_hrs"].notna()
        & df["response_time_hrs"].notna()
        & (df["resolution_time_hrs"] < df["response_time_hrs"]),
        "warning",
        "Resolution time is shorter than first-response time (chronologically impossible).",
    )

    df = df.sort_values("created_at", kind="stable").reset_index(drop=True)
    return df, issues


# ---------------------------------------------------------------------------
# Enrichment
# ---------------------------------------------------------------------------
DERIVED_COLUMNS: tuple[str, ...] = (
    "created_date",
    "created_month",
    "created_week",
    "created_dow",
    "resolved_at",
    "age_hrs",
    "pending_hrs",
    "is_resolved",
    "is_unresolved",
    "is_escalated",
    "priority_rank",
    "rating_bucket",
    "sla_breached",
    "resolution_before_response",
)


def enrich(df: pd.DataFrame, as_of: datetime, sla_hours: float) -> pd.DataFrame:
    """Add every derived column the LLM and anomaly engine rely on."""
    df = df.copy()
    created = pd.to_datetime(df["created_at"])
    as_of_ts = pd.Timestamp(as_of)

    df["created_date"] = created.dt.strftime("%Y-%m-%d")
    df["created_month"] = created.dt.strftime("%Y-%m")
    df["created_week"] = created.dt.strftime("%G-W%V")
    df["created_dow"] = created.dt.strftime("%A")

    has_resolution = df["resolution_time_hrs"].notna()
    resolved_at = created + pd.to_timedelta(df["resolution_time_hrs"].fillna(0), unit="h")
    df["resolved_at"] = resolved_at.where(has_resolution)
    df["resolved_at"] = df["resolved_at"].dt.strftime("%Y-%m-%d %H:%M:%S")

    df["is_resolved"] = df["status"].str.lower().eq(STATUS_RESOLVED).astype("int64")
    df["is_unresolved"] = (1 - df["is_resolved"]).astype("int64")
    df["is_escalated"] = df["status"].str.lower().eq("escalated").astype("int64")

    df["age_hrs"] = ((as_of_ts - created).dt.total_seconds() / 3600.0).round(2)
    df["pending_hrs"] = df["age_hrs"].where(df["is_unresolved"] == 1)
    df["pending_hrs"] = df["pending_hrs"].round(2)

    df["priority_rank"] = (
        df["priority"].str.lower().map(PRIORITY_ORDER).fillna(0).astype("int64")
    )

    rating = df["customer_rating"]
    df["rating_bucket"] = pd.Series(pd.NA, index=df.index, dtype="string")
    df.loc[rating.between(4, 5), "rating_bucket"] = "Positive"
    df.loc[rating.eq(3), "rating_bucket"] = "Neutral"
    df.loc[rating.between(1, 2), "rating_bucket"] = "Negative"

    df["sla_breached"] = (
        (df["is_unresolved"] == 1) & (df["priority_rank"] >= 3) & (df["age_hrs"] > sla_hours)
    ).astype("int64")

    df["resolution_before_response"] = (
        has_resolution
        & df["response_time_hrs"].notna()
        & (df["resolution_time_hrs"] < df["response_time_hrs"])
    ).astype("int64")

    return df


def determine_as_of(df: pd.DataFrame) -> datetime:
    """Anchor for relative time phrases and ticket age.

    The dataset is a historical snapshot (Jan-Mar 2024). Resolving "this month"
    against wall-clock *now* would make every such query return zero rows, which
    is technically correct but useless. We therefore anchor to the last observed
    ticket timestamp and surface that anchor in every API response.
    """
    latest = pd.to_datetime(df["created_at"]).max()
    if pd.isna(latest):
        return datetime.now()
    return latest.to_pydatetime()


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------
def _source_fingerprint(source: Path) -> str:
    """Content hash of the source file.

    Hashing the bytes (not the mtime) keeps the rebuild idempotent even though an
    ingest run also rewrites the canonical CSV next to the workbook.
    """
    digest = hashlib.sha256()
    with source.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    digest.update(SCHEMA_VERSION.encode("utf-8"))
    return digest.hexdigest()


def _write_sqlite(df: pd.DataFrame, db_path: Path, meta: dict[str, str]) -> None:
    """Materialise the dataframe into a fresh SQLite database (atomic swap)."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = db_path.with_suffix(".tmp.db")
    if tmp_path.exists():
        tmp_path.unlink()

    out = df.copy()
    for column in ("created_at",):
        out[column] = pd.to_datetime(out[column]).dt.strftime("%Y-%m-%d %H:%M:%S")
    for column in out.columns:
        if out[column].dtype == "string" or out[column].dtype == object:
            out[column] = out[column].astype(object).where(out[column].notna(), None)

    with closing(sqlite3.connect(tmp_path)) as conn:
        out.to_sql(TABLE, conn, index=False, if_exists="replace")
        conn.execute(
            f"CREATE UNIQUE INDEX IF NOT EXISTS idx_{TABLE}_id ON {TABLE}(ticket_id)"
        )
        for column in ("status", "priority", "category", "agent_id", "created_month"):
            conn.execute(f"CREATE INDEX IF NOT EXISTS idx_{TABLE}_{column} ON {TABLE}({column})")

        conn.execute(f"DROP TABLE IF EXISTS {META_TABLE}")
        conn.execute(f"CREATE TABLE {META_TABLE} (key TEXT PRIMARY KEY, value TEXT)")
        conn.executemany(
            f"INSERT INTO {META_TABLE} (key, value) VALUES (?, ?)",
            [(str(k), str(v)) for k, v in meta.items()],
        )
        conn.commit()

    if db_path.exists():
        db_path.unlink()
    tmp_path.replace(db_path)


def read_meta(db_path: Path | None = None) -> dict[str, str]:
    """Read the ``_meta`` key/value table, returning {} if it does not exist."""
    settings = get_settings()
    db_path = Path(db_path) if db_path is not None else settings.db_path
    if not db_path.exists():
        return {}
    try:
        with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as conn:
            rows = conn.execute(f"SELECT key, value FROM {META_TABLE}").fetchall()
        return {str(k): str(v) for k, v in rows}
    except sqlite3.Error:
        return {}


def _resolve_source(settings: Settings) -> Path:
    """Pick the dataset file.

    Resolution order: an explicit file -> the canonical CSV -> newest workbook/CSV
    in ``data/``. Deterministic so repeated boots always pick the same file.
    """
    source = Path(settings.source_path)
    if source.is_file():
        return source
    if source.is_dir():
        csv_cache = Path(settings.csv_cache_path)
        if csv_cache.is_file():
            return csv_cache
        candidates = sorted(
            [p for p in source.iterdir() if p.suffix.lower() in {".csv", ".xlsx", ".xls"}],
            key=lambda p: p.name,
        )
        if candidates:
            return candidates[0]
    raise FileNotFoundError(
        f"No dataset found at {source}. Place support_tickets.csv (or the .xlsx) in ./data/."
    )


def build_database(
    source: Path | None = None,
    db_path: Path | None = None,
    force: bool = False,
    export_csv: bool = True,
) -> IngestReport:
    """Full ingest pipeline. Idempotent: no-ops when the source is unchanged."""
    settings = get_settings()
    started = datetime.now()
    source = _resolve_source(settings) if source is None else Path(source)
    db_path = Path(db_path) if db_path is not None else settings.db_path

    fingerprint = _source_fingerprint(source)
    meta = read_meta(db_path)
    if not force and meta.get("fingerprint") == fingerprint and db_path.exists():
        logger.info("Database is up to date (%s rows) — skipping rebuild.", meta.get("row_count"))
        return IngestReport(
            source=str(source),
            rows_in=int(meta.get("row_count", 0)),
            rows_out=int(meta.get("row_count", 0)),
            columns=json.loads(meta.get("columns", "[]")),
            as_of=meta.get("as_of", ""),
            issues=[],
            derived_columns=list(DERIVED_COLUMNS),
            duration_ms=0.0,
            rebuilt=False,
        )

    raw = load_source(source)
    rows_in = len(raw)
    clean_df, issues = clean(raw)

    as_of = determine_as_of(clean_df)
    enriched = enrich(clean_df, as_of=as_of, sla_hours=settings.sla_hours)

    if export_csv:
        try:
            csv_path = Path(settings.csv_cache_path)
            if source.resolve() != csv_path.resolve():  # never rewrite the file we just read
                csv_path.parent.mkdir(parents=True, exist_ok=True)
                clean_df.to_csv(csv_path, index=False, encoding="utf-8")
                logger.info("Canonical CSV written to %s", csv_path)
        except OSError as exc:  # pragma: no cover - disk issue only
            logger.warning("Could not write CSV cache: %s", exc)

    meta = {
        "fingerprint": fingerprint,
        "schema_version": SCHEMA_VERSION,
        "source_file": str(source),
        "source_mtime": datetime.fromtimestamp(source.stat().st_mtime).isoformat(timespec="seconds"),
        "ingested_at": datetime.now().isoformat(timespec="seconds"),
        "as_of": as_of.isoformat(timespec="seconds"),
        "row_count": str(len(enriched)),
        "columns": json.dumps(list(enriched.columns)),
        "issues": json.dumps([asdict(i) for i in issues]),
    }
    _write_sqlite(enriched, db_path, meta)

    duration_ms = (datetime.now() - started).total_seconds() * 1000
    logger.info(
        "Ingested %s/%s rows into %s in %.0f ms", len(enriched), rows_in, db_path, duration_ms
    )
    return IngestReport(
        source=str(source),
        rows_in=rows_in,
        rows_out=len(enriched),
        columns=list(enriched.columns),
        as_of=as_of.isoformat(timespec="seconds"),
        issues=issues,
        derived_columns=list(DERIVED_COLUMNS),
        duration_ms=round(duration_ms, 1),
        rebuilt=True,
    )


def ensure_database(force: bool = False) -> IngestReport:
    """Build the database if it is missing or stale. Safe to call on every boot."""
    return build_database(force=force)


def load_dataframe() -> pd.DataFrame:
    """Convenience accessor used by the anomaly engine and tests."""
    settings = get_settings()
    ensure_database()
    with closing(sqlite3.connect(f"file:{settings.db_path}?mode=ro", uri=True)) as conn:
        return pd.read_sql_query(f"SELECT * FROM {TABLE}", conn)


if __name__ == "__main__":  # pragma: no cover - manual entry point
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    report = build_database(force=True)
    print(json.dumps(report.to_dict(), indent=2))
