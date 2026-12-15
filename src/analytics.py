"""Aggregate analytics used by the UI dashboard and ``GET /stats/overview``.

Kept separate from the anomaly engine: this module describes *what is*, the
anomaly engine describes *what is wrong*. Both read the same materialised table,
so figures always agree.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from .config import Settings, get_settings
from .db import dataset_meta
from .ingest import load_dataframe


def _round(value: Any, digits: int = 2) -> float | None:
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return round(number, digits) if np.isfinite(number) else None


def _records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    return [
        {key: (None if pd.isna(value) else value) for key, value in row.items()}
        for row in frame.to_dict(orient="records")
    ]


def overview(df: pd.DataFrame | None = None, settings: Settings | None = None) -> dict[str, Any]:
    """One read of the data, all the headline numbers."""
    settings = settings or get_settings()
    if df is None:
        df = load_dataframe()

    meta = dataset_meta()
    resolved = df[df["is_resolved"] == 1]
    unresolved = df[df["is_unresolved"] == 1]
    rated = df[df["customer_rating"].notna()]

    resolution = resolved["resolution_time_hrs"].dropna()
    first_response = df["response_time_hrs"].dropna()

    by_status = df.groupby("status").size().rename("tickets").reset_index()
    by_priority = (
        df.groupby("priority")
        .agg(
            tickets=("ticket_id", "size"),
            unresolved=("is_unresolved", "sum"),
            avg_resolution_hrs=("resolution_time_hrs", "mean"),
            avg_csat=("customer_rating", "mean"),
        )
        .reset_index()
    )
    by_priority["priority_rank"] = by_priority["priority"].map(
        {"Low": 1, "Medium": 2, "High": 3, "Critical": 4}
    )
    by_priority = by_priority.sort_values("priority_rank", ascending=False)

    by_category = (
        df.groupby("category")
        .agg(
            tickets=("ticket_id", "size"),
            unresolved=("is_unresolved", "sum"),
            avg_resolution_hrs=("resolution_time_hrs", "mean"),
            avg_response_hrs=("response_time_hrs", "mean"),
            avg_csat=("customer_rating", "mean"),
        )
        .reset_index()
    )

    by_month = (
        df.groupby("created_month")
        .agg(
            tickets=("ticket_id", "size"),
            resolved=("is_resolved", "sum"),
            avg_csat=("customer_rating", "mean"),
            avg_resolution_hrs=("resolution_time_hrs", "mean"),
        )
        .reset_index()
        .sort_values("created_month")
    )

    agents = (
        df.groupby("agent_id")
        .agg(
            tickets=("ticket_id", "size"),
            resolved=("is_resolved", "sum"),
            unresolved=("is_unresolved", "sum"),
            sla_breached=("sla_breached", "sum"),
            avg_resolution_hrs=("resolution_time_hrs", "mean"),
            avg_response_hrs=("response_time_hrs", "mean"),
            avg_csat=("customer_rating", "mean"),
            rated_tickets=("customer_rating", "count"),
        )
        .reset_index()
        .sort_values("tickets", ascending=False)
    )

    top_issues = (
        df.groupby("issue_summary")
        .agg(
            tickets=("ticket_id", "size"),
            unresolved=("is_unresolved", "sum"),
            avg_resolution_hrs=("resolution_time_hrs", "mean"),
            avg_csat=("customer_rating", "mean"),
        )
        .reset_index()
        .sort_values("tickets", ascending=False)
        .head(10)
    )

    # Pending-age buckets for the backlog chart.
    pending = unresolved["pending_hrs"].dropna()
    buckets = [
        ("< 24h", int((pending < 24).sum())),
        ("1-3 days", int(((pending >= 24) & (pending < 72)).sum())),
        ("3-7 days", int(((pending >= 72) & (pending < 168)).sum())),
        ("7-14 days", int(((pending >= 168) & (pending < 336)).sum())),
        ("14+ days", int((pending >= 336).sum())),
    ]

    for frame in (by_priority, by_category, by_month, agents, top_issues):
        for column in frame.columns:
            if frame[column].dtype.kind == "f":
                frame[column] = frame[column].round(2)

    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "as_of": meta.get("as_of"),
        "dataset": {
            "rows": int(len(df)),
            "source": meta.get("source_file"),
            "ingested_at": meta.get("ingested_at"),
            "date_range": {"start": str(df["created_date"].min()), "end": str(df["created_date"].max())},
        },
        "kpis": {
            "total_tickets": int(len(df)),
            "resolved_tickets": int(len(resolved)),
            "unresolved_tickets": int(len(unresolved)),
            "escalated_tickets": int(df["is_escalated"].sum()),
            "open_tickets": int((df["status"] == "Open").sum()),
            "resolution_rate_pct": _round(len(resolved) / max(1, len(df)) * 100, 1),
            "sla_breached_tickets": int(df["sla_breached"].sum()),
            "avg_resolution_hrs": _round(resolution.mean()),
            "median_resolution_hrs": _round(resolution.median()),
            "p95_resolution_hrs": _round(resolution.quantile(0.95)),
            "avg_first_response_hrs": _round(first_response.mean()),
            "p95_first_response_hrs": _round(first_response.quantile(0.95)),
            "avg_csat": _round(rated["customer_rating"].mean()),
            "csat_response_rate_pct": _round(len(rated) / max(1, len(resolved)) * 100, 1),
            "negative_csat_tickets": int((rated["customer_rating"] <= 2).sum()),
            "avg_pending_hrs": _round(unresolved["pending_hrs"].mean()),
        },
        "by_status": [
            {"status": str(row["status"]), "tickets": int(row["tickets"])} for _, row in by_status.iterrows()
        ],
        "by_priority": _records(by_priority.drop(columns=["priority_rank"])),
        "by_category": _records(by_category),
        "by_month": _records(by_month),
        "agents": _records(agents),
        "top_issues": _records(top_issues),
        "backlog_age_buckets": [{"bucket": label, "tickets": count} for label, count in buckets],
    }
