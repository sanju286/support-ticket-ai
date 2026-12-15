"""Ingestion tests: aliases, cleaning, derived columns, idempotency."""

from __future__ import annotations

import pandas as pd
import pytest

from src.ingest import (
    COLUMN_ALIASES,
    REQUIRED_COLUMNS,
    build_database,
    clean,
    determine_as_of,
    enrich,
    load_source,
    read_meta,
)


def test_dataset_loads_with_500_rows():
    frame = load_source()
    assert len(frame) == 500


def test_canonical_schema_after_clean():
    frame, issues = clean(load_source())
    for column in REQUIRED_COLUMNS:
        assert column in frame.columns
    assert len(frame) == 500
    assert frame["ticket_id"].is_unique


def test_documented_aliases_are_supported():
    """The brief describes a CSV with resp_time_hrs / resol_time_hrs / cust_rating."""
    raw = pd.DataFrame(
        {
            "ticket_id": ["TKT-999"],
            "created_at": ["2024-02-01 10:00"],
            "category": ["Billing"],
            "priority": ["High"],
            "status": ["Resolved"],
            "resp_time_hrs": [1.5],
            "resol_time_hrs": [4.0],
            "agent_id": ["AGT-01"],
            "cust_rating": [4],
            "issue_summary": ["Incorrect charge on invoice"],
        }
    )
    frame, issues = clean(raw)
    assert list(frame.columns) == list(REQUIRED_COLUMNS)
    assert frame.loc[0, "response_time_hrs"] == 1.5
    assert frame.loc[0, "resolution_time_hrs"] == 4.0
    assert frame.loc[0, "customer_rating"] == 4
    assert issues == []


def test_missing_required_column_raises():
    raw = pd.DataFrame({"ticket_id": ["TKT-1"], "created_at": ["2024-01-01 10:00"]})
    with pytest.raises(ValueError, match="missing required column"):
        clean(raw)


def test_bad_values_are_reported_and_neutralised():
    raw = pd.DataFrame(
        {
            "ticket_id": ["A", "B"],
            "created_at": ["2024-01-01 10:00", "2024-01-02 10:00"],
            "category": ["Billing", "Technical"],
            "priority": ["High", "Low"],
            "status": ["Resolved", "Open"],
            "response_time_hrs": [2.0, -1.0],
            "resolution_time_hrs": [5.0, None],
            "agent_id": ["AGT-01", "AGT-02"],
            "customer_rating": [9, None],
            "issue_summary": ["x", "y"],
        }
    )
    frame, issues = clean(raw)
    checks = {issue.check for issue in issues}
    assert "rating_out_of_range" in checks
    assert "negative_times" in checks
    assert pd.isna(frame.loc[frame.ticket_id == "A", "customer_rating"]).all()
    assert pd.isna(frame.loc[frame.ticket_id == "B", "response_time_hrs"]).all()


def test_derived_columns_are_consistent():
    frame, _ = clean(load_source())
    as_of = determine_as_of(frame)
    enriched = enrich(frame, as_of=as_of, sla_hours=24.0)

    resolved = enriched[enriched["status"] == "Resolved"]
    unresolved = enriched[enriched["status"] != "Resolved"]

    assert (resolved["is_resolved"] == 1).all()
    assert resolved["pending_hrs"].isna().all()
    assert unresolved["pending_hrs"].notna().all()
    assert (enriched["age_hrs"] >= 0).all()
    assert enriched["priority_rank"].between(1, 4).all()
    assert (enriched.loc[enriched["sla_breached"] == 1, "priority_rank"] >= 3).all()
    # resolved_at must equal created_at + resolution_time_hrs
    check = resolved.dropna(subset=["resolved_at"]).head(20)
    for _, row in check.iterrows():
        expected = pd.Timestamp(row["created_at"]) + pd.Timedelta(hours=row["resolution_time_hrs"])
        assert abs((pd.Timestamp(row["resolved_at"]) - expected).total_seconds()) < 60


def test_as_of_is_last_ticket_timestamp():
    frame, _ = clean(load_source())
    as_of = determine_as_of(frame)
    assert as_of == pd.Timestamp(frame["created_at"].max()).to_pydatetime()


def test_rebuild_is_idempotent():
    first = build_database(force=True)
    second = build_database(force=False)
    assert first.rebuilt is True
    assert second.rebuilt is False
    assert read_meta()["row_count"] == "500"
