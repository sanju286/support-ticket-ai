"""Streamlit front end.

The UI is a pure API client — it holds no SQL, no statistics and no model code.
That separation means the same backend can serve a React app, a Slack bot or a
scheduled report without change, and it keeps the UI honest: every number it shows
came from an endpoint a reviewer can call with curl.

Run standalone:  streamlit run ui/streamlit_app.py
Or with the API: python run.py
"""

from __future__ import annotations

import json
import os
from typing import Any

import pandas as pd
import plotly.express as px
import requests
import streamlit as st

API_BASE = os.environ.get("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
TIMEOUT = 240

SEVERITY_COLOURS = {
    "critical": "#b42318",
    "high": "#d9480f",
    "medium": "#b58105",
    "low": "#3b6ea5",
}
SEVERITY_BADGES = {
    "critical": "🔴 CRITICAL",
    "high": "🟠 HIGH",
    "medium": "🟡 MEDIUM",
    "low": "🔵 LOW",
}

st.set_page_config(
    page_title="Support Ticket Intelligence",
    page_icon="🎫",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------------------------
# API helpers
# ---------------------------------------------------------------------------
@st.cache_data(ttl=30, show_spinner=False)
def api_get(path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
    response = requests.get(f"{API_BASE}{path}", params=params or {}, timeout=TIMEOUT)
    response.raise_for_status()
    return response.json()


@st.cache_data(ttl=30, show_spinner=False)
def api_post(path: str, payload: dict[str, Any]) -> dict[str, Any]:
    response = requests.post(f"{API_BASE}{path}", json=payload, timeout=TIMEOUT)
    if response.status_code >= 400:
        detail = response.json().get("detail") if response.headers.get("content-type", "").startswith("application/json") else response.text
        raise requests.HTTPError(f"{response.status_code}: {detail}")
    return response.json()


def _api_alive() -> tuple[bool, str]:
    try:
        data = api_get("/health")
        return True, data.get("status", "unknown")
    except requests.RequestException as exc:
        return False, str(exc)


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("🎫 Support Ticket AI")
    st.caption("Natural-language analytics + anomaly detection")
    st.text_input("API base URL", value=API_BASE, key="api_base", disabled=True)

    alive, status = _api_alive()
    if alive:
        st.success(f"API connected · {status}")
        try:
            health = api_get("/health")
            db = health.get("database", {})
            llm = health.get("llm", {})
            st.metric("Tickets indexed", f"{db.get('row_count', 0):,}")
            st.caption(f"Data as of **{str(db.get('as_of', '—'))[:16]}**")
            provider = llm.get("active_provider")
            if provider:
                st.info(f"LLM: **{provider}** · `{llm.get('model')}`")
            else:
                st.warning("No LLM reachable — deterministic planner is answering.")
            with st.expander("Provider status"):
                st.dataframe(pd.DataFrame(health.get("providers", [])), hide_index=True)
        except requests.RequestException as exc:
            st.warning(f"Health detail unavailable: {exc}")
    else:
        st.error("API unreachable")
        st.code("python run.py", language="bash")
        st.caption(f"{API_BASE} → {status}")

    st.divider()
    st.caption(
        "Ask questions in plain English. The model writes SQL, the server validates "
        "and runs it read-only, and the answer is computed from the returned rows."
    )

if not alive:
    st.title("Support Ticket Intelligence")
    st.error(
        "The API is not reachable. Start the whole system with `python run.py`, "
        "or start only the API with `uvicorn src.api:app --port 8000`."
    )
    st.stop()


# ---------------------------------------------------------------------------
# Data loaders
# ---------------------------------------------------------------------------
@st.cache_data(ttl=60, show_spinner="Loading dashboard…")
def load_overview() -> dict[str, Any]:
    return api_get("/stats/overview")


def render_answer(payload: dict[str, Any]) -> None:
    st.markdown(f"### {payload['answer']}")

    meta_bits = []
    if payload.get("provider"):
        meta_bits.append(f"provider `{payload['provider']}`")
    if payload.get("path"):
        meta_bits.append(f"path `{payload['path']}`")
    if payload.get("confidence") is not None:
        meta_bits.append(f"confidence `{payload['confidence']:.2f}`")
    if payload.get("timings", {}).get("total"):
        meta_bits.append(f"{payload['timings']['total'] / 1000:.1f}s")
    st.caption(" · ".join(meta_bits))

    if payload.get("commentary"):
        st.info(payload["commentary"])

    if payload.get("warning"):
        st.warning(payload["warning"])

    rows = payload.get("rows") or []
    columns = payload.get("columns") or []
    if rows and columns:
        frame = pd.DataFrame(rows, columns=columns)
        st.dataframe(frame, hide_index=True, height=min(420, 60 + 35 * len(frame)))
        st.download_button(
            "Download result as CSV",
            frame.to_csv(index=False).encode("utf-8"),
            file_name="query_result.csv",
            mime="text/csv",
        )
        if payload.get("truncated"):
            st.caption("Result truncated at the configured row cap.")

    if payload.get("sql"):
        with st.expander("Generated SQL"):
            st.code(payload["sql"], language="sql")
            if payload.get("reasoning"):
                st.caption(f"Model reasoning: {payload['reasoning']}")


# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------
overview_tab, ask_tab, anomaly_tab, explorer_tab = st.tabs(
    ["📊 Dashboard", "💬 Ask", "🚨 Anomalies", "🗂 Explorer"]
)


# ------------------------------- Dashboard --------------------------------
with overview_tab:
    data = load_overview()
    kpis = data["kpis"]

    st.subheader("Operations overview")
    st.caption(
        f"{data['dataset']['rows']:,} tickets · "
        f"{data['dataset']['date_range']['start']} → {data['dataset']['date_range']['end']} · "
        f"snapshot as of {data['as_of']}"
    )

    row1 = st.columns(5)
    row1[0].metric("Total tickets", f"{kpis['total_tickets']:,}")
    row1[1].metric("Unresolved", f"{kpis['unresolved_tickets']:,}", f"{100 - kpis['resolution_rate_pct']:.1f}% of queue")
    row1[2].metric("SLA breached", f"{kpis['sla_breached_tickets']:,}", "High/Critical >24h", delta_color="inverse")
    row1[3].metric("Avg resolution", f"{kpis['avg_resolution_hrs']:.1f} h", f"p95 {kpis['p95_resolution_hrs']:.0f} h", delta_color="off")
    row1[4].metric("Avg CSAT", f"{kpis['avg_csat']:.2f} / 5", f"{kpis['csat_response_rate_pct']:.0f}% rated", delta_color="off")

    row2 = st.columns(5)
    row2[0].metric("Open", f"{kpis['open_tickets']:,}")
    row2[1].metric("Escalated", f"{kpis['escalated_tickets']:,}")
    row2[2].metric("Avg first response", f"{kpis['avg_first_response_hrs']:.2f} h")
    row2[3].metric("Median resolution", f"{kpis['median_resolution_hrs']:.1f} h")
    row2[4].metric("Negative CSAT", f"{kpis['negative_csat_tickets']:,}", "1–2 stars", delta_color="inverse")

    st.divider()
    left, middle, right = st.columns([1, 1, 1])

    with left:
        status_df = pd.DataFrame(data["by_status"])
        fig = px.pie(
            status_df,
            names="status",
            values="tickets",
            hole=0.55,
            title="Tickets by status",
            color="status",
            color_discrete_map={"Resolved": "#2f9e44", "Open": "#3b6ea5", "Escalated": "#d9480f"},
        )
        fig.update_traces(textinfo="percent+label")
        st.plotly_chart(fig)

    with middle:
        priority_df = pd.DataFrame(data["by_priority"])
        fig = px.bar(
            priority_df,
            x="priority",
            y=["tickets", "unresolved"],
            barmode="group",
            title="Volume vs unresolved by priority",
            labels={"value": "tickets", "variable": ""},
            color_discrete_sequence=["#adb5bd", "#d9480f"],
        )
        st.plotly_chart(fig)

    with right:
        backlog = pd.DataFrame(data["backlog_age_buckets"])
        fig = px.bar(
            backlog,
            x="bucket",
            y="tickets",
            title="Unresolved backlog age",
            labels={"bucket": "waiting", "tickets": "tickets"},
            color="tickets",
            color_continuous_scale="OrRd",
        )
        fig.update_layout(coloraxis_showscale=False)
        st.plotly_chart(fig)

    left2, right2 = st.columns(2)
    with left2:
        month_df = pd.DataFrame(data["by_month"])
        fig = px.line(
            month_df,
            x="created_month",
            y=["tickets", "resolved"],
            markers=True,
            title="Monthly volume and resolutions",
            labels={"value": "tickets", "created_month": "month", "variable": ""},
        )
        st.plotly_chart(fig)
    with right2:
        cat_df = pd.DataFrame(data["by_category"])
        fig = px.bar(
            cat_df,
            x="category",
            y="avg_csat",
            title="Average CSAT by category",
            text="avg_csat",
            labels={"avg_csat": "average rating", "category": ""},
            color="avg_csat",
            color_continuous_scale="RdYlGn",
            range_color=[3.0, 4.5],
        )
        fig.update_traces(texttemplate="%{text:.2f}")
        fig.update_layout(coloraxis_showscale=False)
        st.plotly_chart(fig)

    st.subheader("Agent scorecard")
    agent_df = pd.DataFrame(data["agents"])
    st.dataframe(
        agent_df.rename(
            columns={
                "agent_id": "Agent",
                "tickets": "Tickets",
                "resolved": "Resolved",
                "unresolved": "Unresolved",
                "sla_breached": "SLA breached",
                "avg_resolution_hrs": "Avg resolution (h)",
                "avg_response_hrs": "Avg response (h)",
                "avg_csat": "Avg CSAT",
                "rated_tickets": "Rated",
            }
        ),
        hide_index=True,
    )

    st.subheader("Most frequent issue types")
    st.dataframe(
        pd.DataFrame(data["top_issues"]).rename(
            columns={
                "issue_summary": "Issue",
                "tickets": "Tickets",
                "unresolved": "Unresolved",
                "avg_resolution_hrs": "Avg resolution (h)",
                "avg_csat": "Avg CSAT",
            }
        ),
        hide_index=True,
    )


# ---------------------------------- Ask -----------------------------------
with ask_tab:
    st.subheader("Ask a question about the tickets")
    st.caption(
        "The question is converted to SQL by the LLM, executed read-only against the "
        "indexed dataset, and answered from the returned rows. Anomaly wording is "
        "routed to the statistical engine."
    )

    examples = api_get("/examples").get("questions", [])
    if "question" not in st.session_state:
        st.session_state.question = examples[0] if examples else ""

    st.write("**Try one:**")
    cols = st.columns(3)
    for index, example in enumerate(examples[:6]):
        if cols[index % 3].button(example, key=f"ex_{index}", width="stretch"):
            st.session_state.question = example

    question = st.text_area(
        "Your question",
        key="question",
        height=90,
        placeholder="e.g. Which agent has the lowest average customer rating?",
    )

    ask_col, opts_col = st.columns([1, 3])
    run = ask_col.button("Ask", type="primary", width="stretch")
    force_planner = opts_col.checkbox("Skip the LLM (use the deterministic planner)", value=False)

    if run and question.strip():
        with st.spinner("Thinking…"):
            try:
                payload = api_post("/query", {"question": question, "use_llm": not force_planner})
                st.session_state["last_answer"] = payload
            except requests.HTTPError as exc:
                st.error(f"Could not answer that: {exc}")
                st.session_state.pop("last_answer", None)
            except requests.RequestException as exc:
                st.error(f"API error: {exc}")

    if st.session_state.get("last_answer"):
        st.divider()
        render_answer(st.session_state["last_answer"])


# -------------------------------- Anomalies -------------------------------
with anomaly_tab:
    st.subheader("Anomaly report")
    st.caption(
        "Deterministic detectors: SLA breaches, backlog rot, robust-z duration "
        "outliers, impossible timestamps, per-agent outliers and speed/quality "
        "mismatches. Every finding is reproducible — no LLM decides what is anomalous."
    )

    controls = st.columns([1, 1, 1, 2])
    severity = controls[0].selectbox("Minimum severity", ["all", "low", "medium", "high", "critical"], index=0)
    narrate = controls[1].checkbox("LLM summary", value=False)
    refresh = controls[2].button("Run detection", width="stretch")

    params: dict[str, Any] = {"narrate": str(narrate).lower()}
    if severity != "all":
        params["severity"] = severity

    with st.spinner("Running detectors…"):
        try:
            report = api_get("/anomalies", params=params)
        except requests.RequestException as exc:
            st.error(f"Could not run detection: {exc}")
            st.stop()

    summary = report["summary"]
    st.markdown("####")
    kpi_cols = st.columns(4)
    kpi_cols[0].metric("Finding groups", summary["total_anomalies"])
    kpi_cols[1].metric("Highest severity", summary["highest_severity"].upper())
    kpi_cols[2].metric("Tickets affected", summary["tickets_affected"])
    kpi_cols[3].metric("Rows scanned", f"{report['scanned_rows']:,}")

    if report.get("narrative"):
        st.info(report["narrative"])
    elif report.get("narrative_note"):
        st.caption(report["narrative_note"])

    if summary["total_anomalies"] == 0:
        st.success("No anomalies matched the current filter.")
    else:
        severities = pd.DataFrame(
            [{"severity": key, "findings": value} for key, value in summary["by_severity"].items()]
        )
        order = ["critical", "high", "medium", "low"]
        severities["order"] = severities["severity"].map({name: i for i, name in enumerate(order)})
        severities = severities.sort_values("order")
        st.plotly_chart(
            px.bar(
                severities,
                x="severity",
                y="findings",
                color="severity",
                color_discrete_map=SEVERITY_COLOURS,
                title="Findings by severity",
            )
        )

        for anomaly in report["anomalies"]:
            badge = SEVERITY_BADGES.get(anomaly["severity"], anomaly["severity"].upper())
            with st.expander(
                f"{badge} · {anomaly['title']} · {anomaly['affected_count']} ticket(s)", expanded=False
            ):
                st.markdown(anomaly["description"])
                st.markdown(f"**Recommended action:** {anomaly['recommendation']}")

                detail_cols = st.columns(3)
                detail_cols[0].caption(f"Detector: `{anomaly['detector']}`")
                if anomaly.get("value") is not None:
                    detail_cols[1].caption(f"Observed: **{anomaly['value']}**")
                if anomaly.get("threshold") is not None:
                    detail_cols[2].caption(f"Threshold: **{anomaly['threshold']}**")

                if anomaly.get("ticket_ids"):
                    st.write("**Sample ticket IDs**")
                    st.code(", ".join(anomaly["ticket_ids"]))

                if anomaly.get("evidence"):
                    with st.expander("Evidence"):
                        st.json(anomaly["evidence"])


# --------------------------------- Explorer -------------------------------
with explorer_tab:
    st.subheader("Browse the ticket table")

    filters = st.columns(4)
    status_filter = filters[0].selectbox("Status", ["Any", "Open", "Resolved", "Escalated"])
    priority_filter = filters[1].selectbox("Priority", ["Any", "Low", "Medium", "High", "Critical"])
    category_filter = filters[2].selectbox("Category", ["Any", "Billing", "Technical", "General"])
    search = filters[3].text_input("Search issue text", "")

    query_params: dict[str, Any] = {"limit": 200}
    if status_filter != "Any":
        query_params["status"] = status_filter
    if priority_filter != "Any":
        query_params["priority"] = priority_filter
    if category_filter != "Any":
        query_params["category"] = category_filter
    if search:
        query_params["search"] = search

    try:
        listing = api_get("/tickets", params=query_params)
    except requests.RequestException as exc:
        st.error(f"Could not load tickets: {exc}")
        st.stop()

    st.caption(f"Showing {listing['returned']} of {listing['total']} matching tickets")
    if listing["items"]:
        frame = pd.DataFrame(listing["items"])
        st.dataframe(frame, hide_index=True, height=520)
        st.download_button(
            "Download filtered tickets as CSV",
            frame.to_csv(index=False).encode("utf-8"),
            file_name="tickets.csv",
            mime="text/csv",
        )
    else:
        st.info("No tickets match those filters.")

    with st.expander("Schema the LLM works with"):
        st.json(api_get("/schema"))
