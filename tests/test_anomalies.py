"""Anomaly engine tests: statistics correctness and report contract."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.anomalies import (
    DETECTORS,
    detect,
    detect_resolution_before_response,
    detect_sla_breaches,
    detect_speed_quality_mismatch,
    robust_zscore,
)
from src.config import get_settings


def test_robust_zscore_flags_a_single_extreme_value():
    values = pd.Series([10, 11, 12, 11, 10, 12, 11, 400])
    z = robust_zscore(values)
    assert z.iloc[-1] > 5
    assert z.iloc[:-1].abs().max() < 2


def test_robust_zscore_handles_constant_series():
    z = robust_zscore(pd.Series([5, 5, 5, 5]))
    assert np.isfinite(z).all()
    assert (z == 0).all()


def test_robust_zscore_handles_nulls():
    z = robust_zscore(pd.Series([1.0, np.nan, 3.0]))
    assert pd.isna(z.iloc[1])


def test_sla_detector_finds_breaches(tickets):
    settings = get_settings()
    findings = detect_sla_breaches(tickets, settings)
    assert findings, "expected at least one SLA finding"
    for finding in findings:
        assert finding.severity in {"critical", "high"}
        assert finding.affected_count > 0
        assert finding.metric == "pending_hrs"
        assert finding.value > settings.sla_hours
        assert finding.ticket_ids


def test_impossible_timestamps_detector(tickets):
    findings = detect_resolution_before_response(tickets, get_settings())
    assert len(findings) == 1
    assert findings[0].affected_count == 28
    assert findings[0].severity == "high"


def test_speed_quality_detector(tickets):
    findings = detect_speed_quality_mismatch(tickets, get_settings())
    assert len(findings) == 1
    assert findings[0].detector == "fast_but_unhappy"


def test_full_report_contract():
    report = detect().to_dict()
    assert report["scanned_rows"] == 500
    assert report["summary"]["total_anomalies"] >= 5
    assert report["summary"]["highest_severity"] in {"critical", "high", "medium", "low"}
    assert len(report["detectors_run"]) == len(DETECTORS)

    detected = {anomaly["detector"] for anomaly in report["anomalies"]}
    assert "sla_breach_unresolved" in detected
    assert "resolution_time_outlier" in detected

    for anomaly in report["anomalies"]:
        assert anomaly["recommendation"]
        assert anomaly["description"]
        assert anomaly["severity"] in {"critical", "high", "medium", "low"}
        assert anomaly["affected_count"] >= 1


def test_severity_filter_is_inclusive():
    critical_only = detect(severity="critical").to_dict()
    everything = detect().to_dict()
    assert critical_only["summary"]["total_anomalies"] <= everything["summary"]["total_anomalies"]
    assert all(a["severity"] == "critical" for a in critical_only["anomalies"])


def test_single_detector_selection():
    report = detect(detector="stale_unresolved").to_dict()
    assert report["detectors_run"] == ["stale_unresolved"]
    assert all(a["detector"] == "stale_unresolved" for a in report["anomalies"])


def test_window_filter_reduces_scope():
    report = detect(since="2024-03-25", until="2024-03-31").to_dict()
    assert report["scanned_rows"] < 500
    assert report["window"] == {"since": "2024-03-25", "until": "2024-03-31"}


def test_report_is_deterministic():
    first = detect().to_dict()
    second = detect().to_dict()
    first_titles = [a["title"] for a in first["anomalies"]]
    second_titles = [a["title"] for a in second["anomalies"]]
    assert first_titles == second_titles
