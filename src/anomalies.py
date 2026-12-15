"""Anomaly detection.

Design decision: **statistics first, LLM second.**

Asking an LLM "are there anomalies?" is unreproducible, unauditable and quietly
wrong on numbers. Instead the detectors below are deterministic, each one returns
structured evidence (value, threshold, affected tickets), and the LLM is used only
to narrate the finished findings. Running the same data twice always produces the
same report — which is what an on-call engineer needs at 3 a.m.

Detector families
-----------------
Rule-based (policy is known):
  * ``sla_breach_unresolved``   — High/Critical still open past the SLA clock
  * ``stale_unresolved``        — Low/Medium tickets rotting in the queue
  * ``resolution_before_response`` — chronologically impossible timestamps
  * ``missing_rating``          — Resolved but never rated (measurement gap)

Statistical (outliers against peer groups):
  * ``resolution_time_outlier`` — robust z-score inside category x priority
  * ``response_time_outlier``   — robust z-score against the global distribution
  * ``agent_resolution_outlier`` — an agent whose mean is far above peers
  * ``agent_rating_outlier``    — an agent whose CSAT is far below peers
  * ``slow_but_satisfied`` / ``fast_but_unhappy`` — speed/quality mismatch
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Iterable

import numpy as np
import pandas as pd

from .config import Settings, get_settings
from .ingest import load_dataframe

logger = logging.getLogger(__name__)

SEVERITY_ORDER = {"critical": 4, "high": 3, "medium": 2, "low": 1, "info": 0}


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------
@dataclass
class Anomaly:
    detector: str
    severity: str
    title: str
    description: str
    affected_count: int
    recommendation: str
    ticket_ids: list[str] = field(default_factory=list)
    metric: str | None = None
    value: float | None = None
    threshold: float | None = None
    group: dict[str, Any] | None = None
    evidence: dict[str, Any] = field(default_factory=dict)
    anomaly_id: str = field(default_factory=lambda: f"ANM-{uuid.uuid4().hex[:8].upper()}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "anomaly_id": self.anomaly_id,
            "detector": self.detector,
            "severity": self.severity,
            "title": self.title,
            "description": self.description,
            "affected_count": int(self.affected_count),
            "metric": self.metric,
            "value": _clean_number(self.value),
            "threshold": _clean_number(self.threshold),
            "group": self.group,
            "ticket_ids": self.ticket_ids,
            "recommendation": self.recommendation,
            "evidence": self.evidence,
        }


def _clean_number(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return None if not np.isfinite(number) else round(number, 2)
    return value


# ---------------------------------------------------------------------------
# Statistical helpers
# ---------------------------------------------------------------------------
def robust_zscore(series: pd.Series) -> pd.Series:
    """Median-absolute-deviation z-score.

    Preferred over mean/std because a handful of 100-hour tickets inflates the
    standard deviation enough to hide themselves — the classic masking problem.
    Falls back to IQR and then std when the MAD collapses to zero.
    """
    values = pd.to_numeric(series, errors="coerce")
    valid = values.dropna()
    if valid.empty:
        return pd.Series(np.nan, index=series.index, dtype="float64")

    median = float(valid.median())
    deviations = (valid - median).abs()
    mad = float(deviations.median())

    if mad > 0:
        scale = 1.4826 * mad
    else:
        q1, q3 = float(valid.quantile(0.25)), float(valid.quantile(0.75))
        scale = (q3 - q1) / 1.349 if q3 > q1 else float(valid.std(ddof=0))
    if not scale or not np.isfinite(scale) or scale <= 0:
        return pd.Series(0.0, index=series.index, dtype="float64")

    return (values - median) / scale


def _ids(frame: pd.DataFrame, limit: int = 10) -> list[str]:
    return [str(v) for v in frame["ticket_id"].head(limit).tolist()]


# ---------------------------------------------------------------------------
# Detectors
# ---------------------------------------------------------------------------
Detector = Callable[[pd.DataFrame, Settings], list[Anomaly]]


def detect_sla_breaches(df: pd.DataFrame, settings: Settings) -> list[Anomaly]:
    """High/Critical tickets that are still unresolved past the SLA clock."""
    findings: list[Anomaly] = []
    candidates = df[(df["is_unresolved"] == 1) & (df["priority_rank"] >= 3)]
    if candidates.empty:
        return findings

    for priority in ("Critical", "High"):
        group = candidates[candidates["priority"] == priority].sort_values(
            "pending_hrs", ascending=False
        )
        breaching = group[group["pending_hrs"] > settings.sla_hours]
        if breaching.empty:
            continue
        worst = breaching.iloc[0]
        findings.append(
            Anomaly(
                detector="sla_breach_unresolved",
                severity="critical" if priority == "Critical" else "high",
                title=f"{priority} tickets unresolved beyond the {settings.sla_hours:g}h SLA",
                description=(
                    f"{len(breaching)} {priority} ticket(s) have been unresolved for more than "
                    f"{settings.sla_hours:g} hours. The oldest ({worst['ticket_id']}) has been "
                    f"waiting {float(worst['pending_hrs']):.0f} hours "
                    f"(~{float(worst['pending_hrs']) / 24:.0f} days) since "
                    f"{worst['created_at']}. Mean wait across the group is "
                    f"{float(breaching['pending_hrs'].mean()):.0f} hours."
                ),
                affected_count=len(breaching),
                recommendation=(
                    f"Escalate the {priority} backlog today: triage oldest-first, confirm an owner "
                    "on every ticket, and publish an ETA to the customer."
                ),
                ticket_ids=_ids(breaching),
                metric="pending_hrs",
                value=float(breaching["pending_hrs"].max()),
                threshold=float(settings.sla_hours),
                group={"priority": priority},
                evidence={
                    "mean_pending_hrs": round(float(breaching["pending_hrs"].mean()), 2),
                    "median_pending_hrs": round(float(breaching["pending_hrs"].median()), 2),
                    "max_pending_hrs": round(float(breaching["pending_hrs"].max()), 2),
                    "by_agent": breaching["agent_id"].value_counts().head(5).to_dict(),
                    "by_status": breaching["status"].value_counts().to_dict(),
                },
            )
        )
    return findings


def detect_stale_unresolved(df: pd.DataFrame, settings: Settings) -> list[Anomaly]:
    """Low/Medium tickets sitting in the queue for longer than the stale window."""
    candidates = df[
        (df["is_unresolved"] == 1)
        & (df["priority_rank"] < 3)
        & (df["pending_hrs"] > settings.stale_hours)
    ].sort_values("pending_hrs", ascending=False)
    if candidates.empty:
        return []

    return [
        Anomaly(
            detector="stale_unresolved",
            severity="medium",
            title=f"{len(candidates)} Low/Medium tickets untouched for over {settings.stale_hours / 24:.0f} days",
            description=(
                f"{len(candidates)} low-severity tickets have been open longer than "
                f"{settings.stale_hours:g} hours without resolution. These do not breach SLA "
                "individually but they inflate the backlog and depress CSAT when a customer "
                f"finally hears back. Oldest: {candidates.iloc[0]['ticket_id']} at "
                f"{float(candidates.iloc[0]['pending_hrs']):.0f} hours."
            ),
            affected_count=len(candidates),
            recommendation=(
                "Introduce a weekly backlog sweep: close out or re-prioritise anything older than "
                "a week, and auto-notify the customer so the ticket does not silently rot."
            ),
            ticket_ids=_ids(candidates),
            metric="pending_hrs",
            value=float(candidates["pending_hrs"].max()),
            threshold=float(settings.stale_hours),
            evidence={
                "by_priority": candidates["priority"].value_counts().to_dict(),
                "by_category": candidates["category"].value_counts().to_dict(),
                "by_agent": candidates["agent_id"].value_counts().head(5).to_dict(),
            },
        )
    ]


def _outlier_detector(
    df: pd.DataFrame,
    settings: Settings,
    column: str,
    detector: str,
    title_prefix: str,
    peer_grouped: bool,
    metric_label: str,
) -> list[Anomaly]:
    """Shared implementation for the two duration outlier detectors."""
    working = df[df[column].notna()].copy()
    if working.empty:
        return []

    if peer_grouped:
        keys = ["category", "priority"]
        sizes = working.groupby(keys)["ticket_id"].transform("size")
        # Small peer groups are statistically useless; score them globally instead.
        global_z = robust_zscore(working[column])
        peer_z = working.groupby(keys, group_keys=False)[column].transform(
            lambda s: robust_zscore(s) if len(s) >= settings.min_peer_group else np.nan
        )
        working["z"] = peer_z.where(peer_z.notna(), global_z)
        working["peer_scope"] = np.where(peer_z.notna(), "category x priority", "global")
    else:
        working["z"] = robust_zscore(working[column])
        working["peer_scope"] = "global"

    flagged = working[working["z"] >= settings.robust_z_threshold].sort_values(
        "z", ascending=False
    )
    if flagged.empty:
        return []

    median = float(working[column].median())
    p95 = float(working[column].quantile(0.95))
    worst = flagged.iloc[0]
    share = len(flagged) / len(working) * 100

    severity = "high" if len(flagged) >= 5 else "medium"
    return [
        Anomaly(
            detector=detector,
            severity=severity,
            title=f"{len(flagged)} {title_prefix} outlier(s) detected",
            description=(
                f"{len(flagged)} ticket(s) ({share:.1f}% of measurable tickets) sit at or beyond "
                f"{settings.robust_z_threshold:g} robust deviations from the {metric_label} median "
                f"of {median:.1f}h. The extreme case is {worst['ticket_id']} "
                f"({worst['category']} / {worst['priority']} / {worst['agent_id']}) at "
                f"{float(worst[column]):.1f}h — {float(worst[column]) / median:.1f}x the median and "
                f"beyond the {p95:.1f}h 95th percentile."
            ),
            affected_count=len(flagged),
            recommendation=(
                f"Review these {title_prefix} outliers individually for a hidden blocker "
                "(waiting on a vendor, mis-routed assignment, reopened ticket). If they cluster on "
                "one agent or category, treat it as a process defect rather than one-off bad luck."
            ),
            ticket_ids=_ids(flagged),
            metric=column,
            value=float(worst[column]),
            threshold=round(float(flagged[column].min()), 2),
            evidence={
                "median_hrs": round(median, 2),
                "p95_hrs": round(p95, 2),
                "max_hrs": round(float(working[column].max()), 2),
                "population": int(len(working)),
                "scoring_scope": worst["peer_scope"],
                "top_outliers": [
                    {
                        "ticket_id": str(row["ticket_id"]),
                        "value_hrs": round(float(row[column]), 2),
                        "robust_z": round(float(row["z"]), 2),
                        "category": str(row["category"]),
                        "priority": str(row["priority"]),
                        "agent_id": str(row["agent_id"]),
                    }
                    for _, row in flagged.head(10).iterrows()
                ],
            },
        )
    ]


def detect_resolution_outliers(df: pd.DataFrame, settings: Settings) -> list[Anomaly]:
    return _outlier_detector(
        df,
        settings,
        column="resolution_time_hrs",
        detector="resolution_time_outlier",
        title_prefix="resolution-time",
        peer_grouped=True,
        metric_label="resolution time",
    )


def detect_response_outliers(df: pd.DataFrame, settings: Settings) -> list[Anomaly]:
    return _outlier_detector(
        df,
        settings,
        column="response_time_hrs",
        detector="response_time_outlier",
        title_prefix="first-response",
        peer_grouped=False,
        metric_label="first response time",
    )


def detect_resolution_before_response(df: pd.DataFrame, settings: Settings) -> list[Anomaly]:
    """Data-integrity defect: a ticket resolved before anyone replied to it."""
    flagged = df[df["resolution_before_response"] == 1]
    if flagged.empty:
        return []
    gap = (flagged["response_time_hrs"] - flagged["resolution_time_hrs"]).abs()
    return [
        Anomaly(
            detector="resolution_before_response",
            severity="high",
            title=f"{len(flagged)} tickets resolved before first response",
            description=(
                f"{len(flagged)} ticket(s) log a resolution time shorter than their first-response "
                f"time, which is chronologically impossible. Median inconsistency is "
                f"{float(gap.median()):.1f}h and the worst is {float(gap.max()):.1f}h. This points at "
                "the ticketing-system event log rather than at agent behaviour."
            ),
            affected_count=len(flagged),
            recommendation=(
                "Audit how first_response and resolution timestamps are captured (likely an "
                "out-of-order event or a timezone offset). Until fixed, treat response-time SLAs as "
                "unreliable for these tickets."
            ),
            ticket_ids=_ids(flagged, 15),
            metric="resolution_time_hrs",
            value=float(gap.max()),
            threshold=0.0,
            evidence={
                "median_inconsistency_hrs": round(float(gap.median()), 2),
                "max_inconsistency_hrs": round(float(gap.max()), 2),
                "by_category": flagged["category"].value_counts().to_dict(),
                "by_agent": flagged["agent_id"].value_counts().head(5).to_dict(),
            },
        )
    ]


def detect_agent_resolution_outliers(df: pd.DataFrame, settings: Settings) -> list[Anomaly]:
    """Agents whose mean resolution time is far above the team."""
    resolved = df[df["is_resolved"] == 1].dropna(subset=["resolution_time_hrs"])
    if len(resolved) < 10:
        return []

    stats = (
        resolved.groupby("agent_id")["resolution_time_hrs"]
        .agg(["mean", "median", "count"])
        .rename(columns={"mean": "avg_hrs", "median": "median_hrs", "count": "tickets"})
    )
    stats = stats[stats["tickets"] >= 10]
    if stats.empty:
        return []

    overall_mean = float(resolved["resolution_time_hrs"].mean())
    overall_std = float(resolved["resolution_time_hrs"].std(ddof=0)) or 1.0
    stats["z"] = (stats["avg_hrs"] - overall_mean) / overall_std

    findings: list[Anomaly] = []
    slow = stats[stats["avg_hrs"] > overall_mean * 1.35].sort_values("avg_hrs", ascending=False)
    for agent, row in slow.iterrows():
        tickets = resolved[resolved["agent_id"] == agent]
        findings.append(
            Anomaly(
                detector="agent_resolution_outlier",
                severity="high" if row["avg_hrs"] > overall_mean * 1.5 else "medium",
                title=f"{agent} resolves tickets {row['avg_hrs'] / overall_mean:.1f}x slower than the team",
                description=(
                    f"{agent} averages {row['avg_hrs']:.1f}h to resolve across {int(row['tickets'])} "
                    f"tickets, versus a team mean of {overall_mean:.1f}h "
                    f"({row['z']:+.1f} standard deviations). Median is {row['median_hrs']:.1f}h, so "
                    "this is a consistent pattern rather than one stalled ticket."
                ),
                affected_count=int(row["tickets"]),
                recommendation=(
                    f"Review {agent}'s queue composition and workload — a high share of escalated "
                    "or Technical tickets would explain it. If not, pair with a high-performing agent."
                ),
                ticket_ids=_ids(tickets.sort_values("resolution_time_hrs", ascending=False)),
                metric="resolution_time_hrs",
                value=float(row["avg_hrs"]),
                threshold=round(overall_mean * 1.35, 2),
                group={"agent_id": str(agent)},
                evidence={
                    "agent_avg_hrs": round(float(row["avg_hrs"]), 2),
                    "team_avg_hrs": round(overall_mean, 2),
                    "z_score": round(float(row["z"]), 2),
                    "tickets": int(row["tickets"]),
                    "priority_mix": tickets["priority"].value_counts().to_dict(),
                    "category_mix": tickets["category"].value_counts().to_dict(),
                },
            )
        )
    return findings


def detect_agent_rating_outliers(df: pd.DataFrame, settings: Settings) -> list[Anomaly]:
    """Agents whose average CSAT is far below the team."""
    rated = df[df["customer_rating"].notna()]
    if len(rated) < 10:
        return []

    stats = rated.groupby("agent_id")["customer_rating"].agg(["mean", "count"])
    stats = stats[stats["count"] >= 10]
    if stats.empty:
        return []

    overall_mean = float(rated["customer_rating"].mean())
    overall_std = float(rated["customer_rating"].std(ddof=0)) or 1.0

    # A quarter of a star is the smallest gap that is worth acting on.
    tolerance = 0.25

    findings: list[Anomaly] = []
    for agent, row in stats.sort_values("mean").iterrows():
        if row["mean"] > overall_mean - tolerance:
            continue
        tickets = rated[rated["agent_id"] == agent]
        unhappy = tickets[tickets["customer_rating"] <= 2]
        findings.append(
            Anomaly(
                detector="agent_rating_outlier",
                severity="high" if row["mean"] < overall_mean - 0.5 else "medium",
                title=f"{agent} averages {row['mean']:.2f}/5 CSAT vs {overall_mean:.2f} team average",
                description=(
                    f"{agent} scores {row['mean']:.2f}/5 across {int(row['count'])} rated tickets, "
                    f"{(row['mean'] - overall_mean):+.2f} below the team mean "
                    f"({(row['mean'] - overall_mean) / overall_std:+.1f} sd). "
                    f"{len(unhappy)} of those tickets ({len(unhappy) / len(tickets) * 100:.0f}%) were "
                    "rated 1-2 stars."
                ),
                affected_count=int(row["count"]),
                recommendation=(
                    f"Pull the {min(5, len(unhappy))} lowest-rated {agent} tickets for a quality "
                    "review. Check tone and closure quality, not just speed."
                ),
                ticket_ids=_ids(unhappy.sort_values("customer_rating"), 10),
                metric="customer_rating",
                value=float(row["mean"]),
                threshold=round(overall_mean - tolerance, 2),
                group={"agent_id": str(agent)},
                evidence={
                    "agent_avg_rating": round(float(row["mean"]), 2),
                    "team_avg_rating": round(overall_mean, 2),
                    "negative_ratings": int(len(unhappy)),
                    "rated_tickets": int(row["count"]),
                },
            )
        )
    return findings


def detect_speed_quality_mismatch(df: pd.DataFrame, settings: Settings) -> list[Anomaly]:
    """Fast resolutions that still earned a 1-2 star rating."""
    rated = df[df["customer_rating"].notna() & df["resolution_time_hrs"].notna()]
    if len(rated) < 20:
        return []

    median = float(rated["resolution_time_hrs"].median())
    flagged = rated[(rated["customer_rating"] <= 2) & (rated["resolution_time_hrs"] <= median)]
    if len(flagged) < 5:
        return []

    all_negative = rated[rated["customer_rating"] <= 2]
    share = len(flagged) / max(1, len(all_negative)) * 100

    return [
        Anomaly(
            detector="fast_but_unhappy",
            severity="medium",
            title=f"{len(flagged)} tickets closed quickly but rated 1-2 stars",
            description=(
                f"{len(flagged)} tickets ({share:.0f}% of all negative ratings) were resolved in "
                f"{median:.1f}h or less — at or below the median — yet the customer still rated them "
                "poorly. Speed is not the constraint on satisfaction for this segment."
            ),
            affected_count=len(flagged),
            recommendation=(
                "These are premature closures, not slow resolutions. Add a quality gate before "
                "closing fast tickets on Technical/API issues and check the closing message template."
            ),
            ticket_ids=_ids(flagged.sort_values("customer_rating"), 10),
            metric="customer_rating",
            value=float(flagged["customer_rating"].mean()),
            threshold=2.0,
            evidence={
                "median_resolution_hrs": round(median, 2),
                "avg_resolution_of_flagged": round(float(flagged["resolution_time_hrs"].mean()), 2),
                "by_category": flagged["category"].value_counts().to_dict(),
                "by_issue": flagged["issue_summary"].value_counts().head(5).to_dict(),
            },
        )
    ]


def detect_missing_ratings(df: pd.DataFrame, settings: Settings) -> list[Anomaly]:
    """Resolved tickets with no CSAT score — a silent measurement gap."""
    resolved = df[df["is_resolved"] == 1]
    missing = resolved[resolved["customer_rating"].isna()]
    if missing.empty:
        return []
    rate = len(missing) / max(1, len(resolved)) * 100
    if rate < 5:
        return []

    return [
        Anomaly(
            detector="missing_rating",
            severity="low",
            title=f"{rate:.0f}% of resolved tickets have no CSAT score",
            description=(
                f"{len(missing)} of {len(resolved)} resolved tickets carry no customer rating, so "
                "every CSAT figure in this report is computed on a partial sample and may be biased "
                "toward customers who chose to respond."
            ),
            affected_count=len(missing),
            recommendation=(
                "Make the post-resolution survey mandatory or trigger it automatically at closure; "
                "until then, report rated-ticket counts next to every average."
            ),
            ticket_ids=_ids(missing),
            metric="customer_rating",
            value=round(rate, 2),
            threshold=5.0,
            evidence={"resolved_tickets": int(len(resolved)), "missing_ratings": int(len(missing))},
        )
    ]


#: Registry — order matters only for report readability.
DETECTORS: tuple[tuple[str, str, Detector], ...] = (
    ("sla_breach_unresolved", "High/Critical tickets still unresolved past the SLA clock.", detect_sla_breaches),
    ("stale_unresolved", "Low/Medium tickets untouched beyond the stale window.", detect_stale_unresolved),
    ("resolution_time_outlier", "Statistically extreme resolution durations.", detect_resolution_outliers),
    ("response_time_outlier", "Statistically extreme first-response durations.", detect_response_outliers),
    ("resolution_before_response", "Resolved before first response (impossible timestamps).", detect_resolution_before_response),
    ("agent_resolution_outlier", "Agents resolving far slower than the team.", detect_agent_resolution_outliers),
    ("agent_rating_outlier", "Agents rated far below the team average.", detect_agent_rating_outliers),
    ("fast_but_unhappy", "Quickly closed tickets that still scored 1-2 stars.", detect_speed_quality_mismatch),
    ("missing_rating", "Resolved tickets without a CSAT score.", detect_missing_ratings),
)


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------
@dataclass
class AnomalyReport:
    generated_at: str
    as_of: str
    scanned_rows: int
    window: dict[str, str | None]
    anomalies: list[Anomaly]
    detectors_run: list[str]
    duration_ms: float

    def to_dict(self) -> dict[str, Any]:
        by_severity: dict[str, int] = {}
        by_detector: dict[str, int] = {}
        for anomaly in self.anomalies:
            by_severity[anomaly.severity] = by_severity.get(anomaly.severity, 0) + 1
            by_detector[anomaly.detector] = by_detector.get(anomaly.detector, 0) + 1

        return {
            "generated_at": self.generated_at,
            "as_of": self.as_of,
            "scanned_rows": self.scanned_rows,
            "window": self.window,
            "summary": {
                "total_anomalies": len(self.anomalies),
                "by_severity": by_severity,
                "by_detector": by_detector,
                "tickets_affected": len(
                    {tid for anomaly in self.anomalies for tid in anomaly.ticket_ids}
                ),
                "highest_severity": max(
                    (a.severity for a in self.anomalies),
                    key=lambda s: SEVERITY_ORDER.get(s, 0),
                    default="none",
                ),
            },
            "detectors_run": self.detectors_run,
            "anomalies": [a.to_dict() for a in self.anomalies],
            "duration_ms": round(self.duration_ms, 1),
        }


def detect(
    df: pd.DataFrame | None = None,
    settings: Settings | None = None,
    severity: str | None = None,
    detector: str | None = None,
    since: str | None = None,
    until: str | None = None,
    limit: int | None = None,
) -> AnomalyReport:
    """Run every detector and return a ranked, filterable report."""
    started = datetime.now()
    settings = settings or get_settings()
    if df is None:
        df = load_dataframe()

    window = {"since": since, "until": until}
    scoped = df
    if since:
        scoped = scoped[scoped["created_date"] >= since]
    if until:
        scoped = scoped[scoped["created_date"] <= until]

    results: list[Anomaly] = []
    run: list[str] = []
    for name, _description, detector_fn in DETECTORS:
        if detector and detector != name:
            continue
        try:
            results.extend(detector_fn(scoped, settings))
            run.append(name)
        except Exception as exc:  # one bad detector must not sink the report
            logger.exception("Detector %s failed: %s", name, exc)

    results.sort(
        key=lambda a: (SEVERITY_ORDER.get(a.severity, 0), a.affected_count),
        reverse=True,
    )

    if severity:
        minimum = SEVERITY_ORDER.get(severity.lower(), 0)
        results = [a for a in results if SEVERITY_ORDER.get(a.severity, 0) >= minimum]
    if limit:
        results = results[:limit]

    as_of_value = ""
    try:
        from .db import dataset_meta

        as_of_value = str(dataset_meta().get("as_of") or "")
    except Exception:  # pragma: no cover
        pass

    duration = (datetime.now() - started).total_seconds() * 1000
    return AnomalyReport(
        generated_at=datetime.now().isoformat(timespec="seconds"),
        as_of=as_of_value,
        scanned_rows=int(len(scoped)),
        window=window,
        anomalies=results,
        detectors_run=run,
        duration_ms=duration,
    )


def narrate(report: dict[str, Any], llm=None) -> str | None:
    """Optional LLM summary of an already-computed report."""
    if llm is None:
        return None
    try:
        from . import prompts

        condensed = {
            "summary": report["summary"],
            "window": report["window"],
            "anomalies": [
                {
                    "severity": a["severity"],
                    "title": a["title"],
                    "affected_count": a["affected_count"],
                    "value": a["value"],
                }
                for a in report["anomalies"]
            ],
        }
        response = llm.generate(
            system=prompts.anomaly_system_prompt(),
            user=prompts.anomaly_narrative_prompt(condensed),
            temperature=0.2,
            max_tokens=400,
        )
        return response.text.strip()
    except Exception as exc:  # narrative is a nice-to-have
        logger.warning("Anomaly narration failed: %s", exc)
        return None
