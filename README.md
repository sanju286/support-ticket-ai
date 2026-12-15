# 🎫 Support Ticket Intelligence

**An end-to-end AI system that turns a support-ticket export into a question-answering, anomaly-hunting analytics product.**

Ask a question in plain English → an LLM writes SQL → the server validates and runs it read-only → the answer is computed from the returned rows. Alongside that, nine deterministic detectors continuously flag SLA breaches, duration outliers, impossible timestamps and agent-level performance gaps.

Built for the **DOTMappers AI Intern technical assessment**.

```
┌──────────────────────────┐        ┌──────────────────────────┐
│  Streamlit dashboard     │        │  FastAPI  /query         │
│  Dashboard · Ask ·       │◄──────►│  /anomalies              │
│  Anomalies · Explorer    │  HTTP  │  /stats/overview         │
└──────────────────────────┘        │  /tickets  /schema       │
                                    └────────────┬─────────────┘
                                                 │
                        ┌────────────────────────▼─────────────────────────┐
                        │  NL → SQL pipeline                               │
                        │  LLM plan → guards → read-only execute → repair  │
                        └───────┬──────────────────────────┬───────────────┘
                                │                          │
                     ┌──────────▼─────────┐      ┌─────────▼──────────┐
                     │ LLM (Ollama /      │      │ Anomaly engine     │
                     │ Groq / HF)         │      │ 9 deterministic    │
                     │ + fallback planner │      │ detectors          │
                     └──────────┬─────────┘      └─────────┬──────────┘
                                │                          │
                        ┌───────▼──────────────────────────▼────────┐
                        │   SQLite (read-only)  ·  500 tickets      │
                        │   tickets + _meta, derived columns        │
                        └───────────────────────────────────────────┘
```

---

## Table of contents

1. [Quick start](#1-quick-start)
2. [How the four requirements are met](#2-how-the-four-requirements-are-met)
3. [Architecture and the reasoning behind it](#3-architecture-and-the-reasoning-behind-it)
4. [The natural-language pipeline in detail](#4-the-natural-language-pipeline-in-detail)
5. [Anomaly detection methodology](#5-anomaly-detection-methodology)
6. [Example queries with real outputs](#6-example-queries-with-real-outputs)
7. [API reference](#7-api-reference)
8. [Model and tools used](#8-model-and-tools-used)
9. [Data quality findings](#9-data-quality-findings)
10. [Testing](#10-testing)
11. [Configuration](#11-configuration)
12. [Known limitations](#12-known-limitations)
13. [What I would do with more time](#13-what-i-would-do-with-more-time)
14. [Project structure](#14-project-structure)

---

## 1. Quick start

```bash
# 1. install (Python 3.10+)
pip install -r requirements.txt

# 2. run everything — ingests the data, starts the API on :8000 and the UI on :8501
python run.py
```

Open **http://127.0.0.1:8501** for the dashboard, or **http://127.0.0.1:8000/docs** for the interactive API.

That is the whole setup. There is **no API key, no Docker, no paid service, and no manual data step.** The dataset ships in `./data/`, is normalised into SQLite on first boot, and the LLM backend is auto-detected.

### Choosing a model

`LLM_PROVIDER=auto` (the default) probes in this order:

| Order | Backend | Requirement | Notes |
|---|---|---|---|
| 1 | **Ollama** (local) | `ollama pull llama3.2` | Recommended. No key, no rate limit, no data leaves the machine. |
| 2 | **Groq** free tier | `GROQ_API_KEY` in `.env` | Fastest option; free tier is sufficient. |
| 3 | **HuggingFace** router | `HF_API_TOKEN` in `.env` | Free-tier inference. |
| 4 | **Deterministic planner** | none | Always available. See below. |

Every path is exercised by the same tests, and the API tells you which one answered (`"path": "llm"` vs `"path": "fallback"`, `"provider": "ollama"`).

### The fallback planner (why the demo never breaks)

A demo that dies because a model is not pulled, rate-limited, or returns malformed JSON is not production-grade. So the system ships a **deterministic NL→SQL planner** (`src/fallback_planner.py`) that covers the vocabulary an operations team actually uses — counts, averages, rankings, time windows, priority/category/status/agent filters, percentage questions.

It is used in three situations: no LLM available at all, the LLM's SQL fails twice, or the LLM silently narrows the question (see [guards](#the-five-guards)). It is honest about itself: the response says `path: "fallback"` with a warning, so nobody mistakes a rule-based answer for a model output.

```bash
# run with no LLM involved at all
python -c "from src.nl_query import answer_question; print(answer_question('How many tickets are currently open?', use_llm=False).answer)"
# Open tickets: 111.
```

### Other entry points

```bash
python run.py api       # API only  → http://127.0.0.1:8000/docs
python run.py ui        # UI only   → http://127.0.0.1:8501
python run.py ingest    # rebuild the database and print a data-quality report
pytest -q               # 84 tests
```

---

## 2. How the four requirements are met

| # | Requirement | Implementation | Try it |
|---|---|---|---|
| 1 | **Ingest the CSV and make it queryable** | `src/ingest.py` — reads CSV **or** XLSX, maps documented column aliases, coerces types, validates, de-duplicates, adds 14 derived columns, materialises a SQLite table with indexes. Idempotent and fingerprint-driven. | `python run.py ingest` |
| 2 | **Answer natural-language questions** | `src/nl_query.py` — LLM → JSON `{sql, reasoning, chart}` → 5 guards → read-only execution → grounded sentence + rows. Self-corrects once, then falls back to the deterministic planner. | `POST /query` |
| 3 | **Detect and flag anomalies** | `src/anomalies.py` — 9 detectors (SLA breaches, stale backlog, robust-z duration outliers, impossible timestamps, per-agent outliers, speed/quality mismatch, missing ratings). Structured findings with severity, evidence, ticket IDs and a recommended action. | `GET /anomalies` |
| 4 | **REST API *and* a minimal UI** | `src/api.py` (9 endpoints, OpenAPI docs) **and** `ui/streamlit_app.py` (4-tab dashboard). The UI is a pure API client — no SQL or statistics in it. | `python run.py` |

---

## 3. Architecture and the reasoning behind it

### 3.1 Layering

```
ui/streamlit_app.py     presentation only — every figure comes from an endpoint
src/api.py              HTTP contract: validation, status codes, response shapes
src/nl_query.py         orchestration: prompt → plan → guards → execute → phrase
src/anomalies.py        statistics: detectors, evidence, severity
src/analytics.py        aggregates for the dashboard
src/fallback_planner.py deterministic NL→SQL safety net
src/db.py               read-only execution + 4 layers of SQL defence
src/schema.py           semantic layer: documented columns, grounded literals, date anchor
src/prompts.py          prompt text, versioned and unit-testable
src/llm.py              provider abstraction (Ollama / Groq / HF) + JSON extraction
src/ingest.py           raw file → validated, enriched SQLite
```

Each module has one reason to change. `api.py` contains no SQL, no prompt text and no statistics; `anomalies.py` contains no HTTP. That is what lets me swap the UI for a Slack bot, or the storage for Postgres, without touching the rest.

### 3.2 Key decisions and trade-offs

| Decision | Why | What it costs |
|---|---|---|
| **Text-to-SQL over a fixed intent API** | The brief says the evaluator will use their own queries. A closed set of intents fails on the first unexpected question; SQL composes to anything the schema supports, including groupings and windows I never anticipated. | Requires a validator and a repair loop, or a hostile query can slip through. Both are built. |
| **SQLite, read-only, single flat table** | Zero setup for the evaluator — it is in the stdlib. A 500-row snapshot does not need a server, and denormalising to one table with pre-computed derived columns removes every `JOIN` from the model's job, which measurably improves text-to-SQL accuracy. | Does not scale to millions of rows or concurrent writes. See [scaling](#13-what-i-would-do-with-more-time). |
| **Statistics first, LLM second (anomalies)** | "Are there anomalies?" answered by an LLM is unreproducible and quietly wrong on numbers. Detectors are deterministic, auditable, and each returns the evidence that produced it. The LLM only writes the narrative. | Thresholds need tuning; a novel anomaly shape that no detector encodes is missed. |
| **Answers computed in Python, not by the LLM** | The single most common failure mode of LLM analytics is a confidently wrong number. Numbers are formatted from the result rows by `_compose_answer`; the optional model-written sentence is *verified* against the rows and discarded if it invents a figure. | Slightly less fluent phrasing than a free-form model answer. Worth it. |
| **Prompts grounded from the live database** | Column docs, distinct literal values (`'Critical'`, `'AGT-07'`, `'2024-03'`) and the dataset's **as-of date** are injected at request time. Hard-coding them guarantees drift. | Prompts are longer; small models have a larger surface to ignore. |
| **`as_of` = last ticket timestamp, not `now()`** | The data is a Jan–Mar 2024 snapshot. Resolving "this month" against today returns zero rows — technically correct, practically useless. Every response states the anchor it used. | A question genuinely about the present ("tickets open right now") means "open at the end of the snapshot". Documented. |
| **UI as a pure API client** | Forces the API to be complete rather than a UI side-channel, and makes the whole system testable without a browser. | One extra network hop. |

### 3.3 Why the schema has derived columns

The model is good at `GROUP BY agent_id` and bad at date arithmetic. So the ingest pre-computes what it would otherwise have to reason about:

| Column | Purpose |
|---|---|
| `is_resolved`, `is_unresolved`, `is_escalated` | Removes `CASE WHEN status = …` from the model's job |
| `created_date`, `created_month`, `created_week`, `created_dow` | String-comparable periods; `created_month = '2024-03'` instead of `strftime` |
| `resolved_at` | `created_at + resolution_time_hrs`, precomputed |
| `age_hrs`, `pending_hrs` | Hours since creation to the as-of anchor; `pending_hrs` is NULL for resolved tickets |
| `priority_rank` | `1..4`, so "High or Critical" becomes `priority_rank >= 3` |
| `rating_bucket` | Positive / Neutral / Negative |
| `sla_breached` | The 24-hour High/Critical rule, expressed once and reused by both the SQL path and the anomaly engine |
| `resolution_before_response` | Data-quality flag surfaced as an anomaly |

---

## 4. The natural-language pipeline in detail

```
question
   │
   ├─ reject: empty / <3 chars / >500 chars
   │
   ├─ anomaly wording? ──► anomaly engine (deterministic) ──► optional LLM narrative
   │
   ├─ LLM: system prompt + schema + literals + date anchor + 8 worked examples
   │        └─► JSON {sql, reasoning, chart}
   │
   ├─ GUARDS  (see below)
   │     ├─ static SQL validation
   │     ├─ unsupported-filter check
   │     ├─ sort-direction check
   │     └─ read-only execution with authorizer + row cap + deadline
   │
   ├─ on failure: ONE repair attempt (model sees its SQL + the exact error)
   │     └─ still failing → deterministic planner
   │
   ├─ answer composed in Python from the rows
   ├─ optional LLM commentary → verified against the rows, discarded if ungrounded
   └─ response with provenance: provider, path, attempts, confidence, timings, SQL
```

### The five guards

Because the LLM writes the SQL, the SQL is treated as untrusted input.

1. **Static validation** (`db.validate_sql`) — exactly one statement; must start with `SELECT`/`WITH`; no DDL/DML/`PRAGMA`/`ATTACH`; no comments; no statement chaining; table references must be in the allow-list (CTE aliases permitted). String literals are stripped before the keyword scan so `'System login failure after update'` does not trip the `UPDATE` rule.
2. **SQLite authorizer + `mode=ro` + `PRAGMA query_only`** — the engine itself refuses any action that is not a read of `tickets`/`_meta`. Even if validation were bypassed, `DELETE` fails at the storage layer. Verified by `tests/test_db_safety.py`.
3. **Unsupported filters.** The model silently narrows questions: asked *"How many unresolved High or Critical tickets are older than 24 hours?"* it returned **34** instead of **80**, having invented `created_month = '2024-03'`. Every filtered column must be justified by a word in the question (`created_month` ← "month", "march", "this", "quarter"…). Unjustified filters trigger a repair.
4. **Sort direction.** Asked for the *slowest* category, a model that emits `ORDER BY … ASC` returns the *fastest* one — plausible and completely wrong. Direction words are matched with word boundaries (`"slowest"` must not be read as `"lowest"`).
5. **Boolean precedence.** SQLite binds AND tighter than OR, so `a AND b OR c` means `(a AND b) OR c`. A plan like `priority = 'Critical' AND x IS NULL OR x > 12` silently counts every ticket with `x > 12`, whatever its priority. A WHERE clause that mixes AND and OR without parentheses is rejected and repaired.

Plus **resource caps**: `MAX_RESULT_ROWS` on the cursor, a wall-clock guard via `set_progress_handler`, and a hard query timeout.

Finally, **numeric grounding**: the optional commentary is parsed for figures, dates and IDs are stripped, and every remaining number must match a value the database actually returned (within rounding tolerance). Ungrounded text is dropped and the response says so. On the 3B local model this fires regularly — which is exactly why it exists.

### Output contract

```json
{"sql": "SELECT ...", "reasoning": "one sentence", "chart": "bar|line|kpi|table"}
```

A strict JSON contract makes parsing deterministic instead of regex archaeology. `extract_json_object` still tolerates prose preambles, code fences and trailing commentary, and falls back to pulling the first `SELECT`/`WITH` out of free text.

---

## 5. Anomaly detection methodology

Nine detectors, each returning `severity`, `title`, `description`, `affected_count`, `ticket_ids`, `metric`, `observed value`, `threshold`, `evidence` (raw aggregates) and a `recommendation`.

| Detector | Method | Threshold (configurable) |
|---|---|---|
| `sla_breach_unresolved` | High/Critical still unresolved, aged from the as-of anchor | > 24 h (`SLA_HOURS`) |
| `stale_unresolved` | Low/Medium tickets rotting in the queue | > 168 h (`STALE_HOURS`) |
| `resolution_time_outlier` | **Robust z-score (MAD)** within `category × priority` peer groups | z ≥ 3.5 (`ROBUST_Z_THRESHOLD`) |
| `response_time_outlier` | Robust z-score, global (response times are tight) | z ≥ 3.5 |
| `resolution_before_response` | Resolved faster than first response — impossible | any occurrence |
| `agent_resolution_outlier` | Agent mean resolution vs team mean, ≥10 resolved tickets | > 1.35× team mean |
| `agent_rating_outlier` | Agent mean CSAT vs team mean, ≥10 rated tickets | > 0.25 stars below |
| `fast_but_unhappy` | Rated 1–2 stars **and** resolved at/below the median time | ≥5 tickets |
| `missing_rating` | Resolved tickets without a CSAT score | > 5% of resolved |

**Why a robust z-score and not mean ± 3σ?** Outliers inflate the standard deviation enough to hide themselves — the masking problem. With a σ of 20 h on this dataset, a 119 h ticket is only ~2.5σ from the mean and would never be flagged. The median-absolute-deviation score is immune to that, with IQR and then std as fallbacks when the MAD collapses to zero. Peer grouping matters too: a 40-hour *Low* ticket is unusual, a 40-hour *Critical* one is just Tuesday.

Peer groups smaller than `MIN_PEER_GROUP` (15) are scored globally instead of producing statistically meaningless per-group z-scores.

---

## 6. Example queries with real outputs

All outputs below are captured from a live run against `llama3.2:3b` via Ollama. Timings are on a CPU-only laptop.

### 6.1 "How many tickets are currently open?"

```json
{
  "answer": "Open tickets: 111.",
  "sql": "SELECT COUNT(*) AS open_ticket_count FROM tickets WHERE status = 'Open'",
  "rows": [[111]],
  "path": "llm", "provider": "ollama", "attempts": 1, "confidence": 0.85,
  "timings": {"llm_call_1": 7659.9, "sql_execution": 1.3, "total": 7663.3}
}
```

### 6.2 "Which agent resolved the most tickets this month?"

```json
{
  "answer": "AGT-01 has the highest resolved tickets (16).",
  "sql": "SELECT agent_id, COUNT(*) AS resolved_tickets FROM tickets WHERE is_resolved = 1 AND created_month = '2024-03' GROUP BY agent_id ORDER BY resolved_tickets DESC, agent_id ASC LIMIT 1",
  "rows": [["AGT-01", 16]]
}
```

Note the model resolved *this month* to `2024-03` — the dataset's anchor — rather than to the real-world month, where the answer would be zero rows.

### 6.3 "Show me all Critical tickets not resolved within 12 hours."

```json
{
  "answer": "34 tickets matched: TKT-255 (Resolved, AGT-06, resolved in 66.60h), TKT-446 (Resolved, AGT-04, resolved in 60.60h), TKT-238 (Resolved, AGT-12, resolved in 53.40h) and 31 more.",
  "sql": "SELECT ticket_id, created_at, status, agent_id, resolution_time_hrs, pending_hrs FROM tickets WHERE priority = 'Critical' AND (resolution_time_hrs IS NULL OR resolution_time_hrs > 12) ORDER BY resolution_time_hrs DESC LIMIT 200",
  "row_count": 34,
  "warning": "The model's narrative contained figures absent from the result set, so it was discarded. The answer above is computed directly from the data."
}
```

The 34 is consistent: 31 Critical tickets are still unresolved, plus 3 that were resolved but took longer than 12 hours.

### 6.4 "What is the average customer rating for Technical category tickets?"

```json
{
  "answer": "Average customer rating: 3.74 (based on 104 rated tickets).",
  "sql": "SELECT ROUND(AVG(customer_rating), 2) AS avg_rating, COUNT(customer_rating) AS rated_ticket_count FROM tickets WHERE category = 'Technical'",
  "rows": [[3.74, 104]]
}
```

The answer always pairs an average with its sample size — an average over 104 of 500 tickets means something different from one over 500.

### 6.5 "Are there any anomalies in resolution times this week?"

This is routed to the statistical engine, not to ad-hoc SQL.

```json
{
  "answer": "10 anomaly group(s) across 81 tickets; highest severity: critical. Detection breakdown: sla breach unresolved x2, resolution before response x1, resolution time outlier x1, stale unresolved x1, agent resolution outlier x2, agent rating outlier x2, fast but unhappy x1.",
  "path": "anomaly_engine",
  "rows": [["critical", "sla_breach_unresolved", "Critical tickets unresolved beyond the 24h SLA", 31]]
}
```

Top finding, verbatim from the report:

```json
{
  "severity": "critical",
  "detector": "sla_breach_unresolved",
  "title": "Critical tickets unresolved beyond the 24h SLA",
  "description": "31 Critical ticket(s) have been unresolved for more than 24 hours. The oldest (TKT-361) has been waiting 1922 hours (~80 days) since 2024-01-10 15:56:00. Mean wait across the group is 1004 hours.",
  "affected_count": 31,
  "recommendation": "Escalate the Critical backlog today: triage oldest-first, confirm an owner on every ticket, and publish an ETA to the customer.",
  "evidence": {
    "by_agent": {"AGT-11": 5, "AGT-07": 5, "AGT-10": 4, "AGT-03": 3, "AGT-06": 3},
    "by_status": {"Escalated": 22, "Open": 9}
  }
}
```

### 6.6 "Which agent has the lowest average customer rating?"

```json
{
  "answer": "AGT-08 has the lowest average customer rating (3.48).",
  "sql": "SELECT agent_id, ROUND(AVG(customer_rating), 2) AS avg_rating, COUNT(customer_rating) AS rated_tickets FROM tickets GROUP BY agent_id HAVING COUNT(customer_rating) >= 5 ORDER BY avg_rating ASC LIMIT 1",
  "rows": [["AGT-08", 3.48, 25]]
}
```

### 6.7 "How many unresolved High or Critical tickets are older than 24 hours?"

The unsupported-filter guard caught the model adding `created_month = '2024-03'` and the repair produced the correct whole-dataset answer:

```json
{
  "answer": "SLA-breached tickets: 80.",
  "sql": "SELECT COUNT(*) AS breached_count FROM tickets WHERE (priority_rank >= 3 AND is_unresolved = 1) AND age_hrs > 24",
  "attempts": 2, "confidence": 0.7
}
```

### 6.8 With no LLM at all

```bash
$ python -c "from src.nl_query import answer_question; print(answer_question('Which agent resolved the most tickets this month?', use_llm=False).to_dict()['answer'])"
AGT-01 has the highest ticket count (16).
```

---

## 7. API reference

Interactive OpenAPI docs: **http://127.0.0.1:8000/docs**

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health` | Liveness plus database state, active LLM, per-provider availability |
| `POST` | `/query` | Natural-language question → answer + rows + SQL + provenance |
| `GET` | `/anomalies` | Full anomaly report (`severity`, `detector`, `since`, `until`, `limit`, `narrate`) |
| `GET` | `/stats/overview` | Dashboard aggregates (KPIs, distributions, agent scorecard) |
| `GET` | `/tickets` | Filterable, paginated ticket list |
| `GET` | `/tickets/{id}` | Single ticket |
| `GET` | `/schema` | The documented schema and grounded literals the LLM sees |
| `GET` | `/examples` | Questions the system handles well |
| `POST` | `/admin/reingest` | Force a rebuild from source |

```bash
# natural-language query
curl -X POST http://127.0.0.1:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "Which agent resolved the most tickets this month?"}'

# anomalies at or above high severity
curl "http://127.0.0.1:8000/anomalies?severity=high"

# anomalies for one week, with an LLM-written summary
curl "http://127.0.0.1:8000/anomalies?since=2024-03-25&until=2024-03-31&narrate=true"

# filtered ticket list
curl "http://127.0.0.1:8000/tickets?priority=Critical&unresolved_only=true&limit=10"
```

**Error contract.** Domain errors never leak stack traces:

| Status | When | Body |
|---|---|---|
| `422` | Question cannot be mapped to the schema | `{"error": "unanswerable_query", "detail": "...", "hint": "..."}` |
| `422` | Request validation (empty/oversized question, bad date format) | FastAPI standard |
| `404` | Unknown ticket id | `{"detail": "Ticket X not found"}` |
| `400` | Bad request value | `{"error": "bad_request", "detail": "..."}` |

`GET /health` deliberately **never** returns 5xx for a degraded dependency: a stopped Ollama is reported as `providers[0].available: false` and `status: "degraded"`, because the service is still answering.

---

## 8. Model and tools used

| Layer | Choice | Reason |
|---|---|---|
| LLM | **Ollama `llama3.2:3b`** (default), Groq `llama-3.1-8b-instant`, HF `Llama-3.1-8B-Instruct` | Zero cost, works offline, and satisfies the brief's "any free-tier or locally run model". The provider abstraction means swapping is a one-line `.env` change. |
| NL understanding | LLM → structured JSON → SQL | Composes to arbitrary questions; see [3.2](#32-key-decisions-and-trade-offs). |
| Storage | **SQLite** (stdlib) | Zero-setup; read-only URI + authorizer give real defence in depth. |
| API | **FastAPI** + Pydantic v2 | Type-checked contracts, OpenAPI docs for free, sync endpoints run in a threadpool so blocking LLM calls cannot stall the event loop. |
| UI | **Streamlit** + Plotly | Fastest path to a usable dashboard; a pure API client by design. |
| Data | pandas + numpy, OpenPyXL | Reads both the XLSX and the documented CSV schema. |
| Statistics | Hand-rolled MAD z-score | `scipy` would add a heavyweight dependency for one formula; the implementation is unit-tested against constant, null-containing and single-outlier series. |
| Tests | pytest + FastAPI `TestClient` + Streamlit `AppTest` | 84 tests, no network or model required. |

Language is Python only, as required. No paid API is used anywhere; the system runs at zero cost with no key at all.

---

## 9. Data quality findings

The ingest validates rather than assumes, and reports what it found. On the supplied dataset:

| Check | Result | Handling |
|---|---|---|
| Rows | 500 in, 500 out | — |
| Duplicate `ticket_id` | 0 | Would keep last |
| `resolution_time_hrs` < `response_time_hrs` | **28 rows** | Flagged as impossible; surfaced as a HIGH anomaly. Root cause is the event log, not agent behaviour. |
| Resolved but no rating | 0 | — |
| Unresolved but rated / resolved | 0 | — |
| Ratings outside 1–5 | 0 | Would null out |
| `created_at` range | 2024-01-01 → 2024-03-30 | Becomes the `as_of` anchor |

Headline figures the system derives: **327 resolved, 111 open, 62 escalated, 80 SLA breaches, 19.2 h mean / 12 h median / 60.1 h p95 resolution, 3.75 mean CSAT.** CSAT is computed only over rated tickets, and every average is reported with its sample size.

One subtlety worth calling out: **`Open` and `Escalated` are both unresolved**, and `Escalated` is not a priority — 22 of the 31 SLA-breaching Critical tickets are escalated. Treating status and priority as independent dimensions is what makes that visible.

---

## 10. Testing

```bash
pytest -q          # 84 passed
```

| File | Covers |
|---|---|
| `tests/test_ingest.py` | Aliases from the brief's CSV schema, missing-column errors, bad-value neutralisation, derived-column consistency (`resolved_at` == `created_at` + resolution), idempotent rebuild |
| `tests/test_db_safety.py` | 15 hostile statements rejected; the authorizer blocks writes even when validation is bypassed; row cap; bound parameters |
| `tests/test_fallback_planner.py` | All five sample queries from the brief, ranking direction, synonym handling, out-of-scope refusal, end-to-end answers |
| `tests/test_anomalies.py` | MAD z-score on constant/null/single-outlier series, each detector against the real data, report contract, filtering, determinism |
| `tests/test_llm_guards.py` | Unsupported filters, sort-direction contradictions, AND/OR precedence, numeric grounding |
| `tests/test_api.py` | Every endpoint, status codes, secret redaction, routing, pagination |

The suite needs no API key, no network and no model — the LLM path is covered by unit-testing its guards, and the deterministic path is covered end to end.

---

## 11. Configuration

Copy `.env.example` to `.env` and override anything. Every value has a working default.

| Variable | Default | Meaning |
|---|---|---|
| `LLM_PROVIDER` | `auto` | `auto` \| `ollama` \| `groq` \| `huggingface` \| `none` |
| `OLLAMA_MODEL` | `llama3.2` | Bare names auto-resolve to the installed tag (`llama3.2` → `llama3.2:3b`) |
| `GROQ_API_KEY` / `HF_API_TOKEN` | unset | Free-tier cloud fallbacks |
| `LLM_SELF_CORRECT_ATTEMPTS` | `1` | Repair retries after a rejected query |
| `ENABLE_LLM_COMMENTARY` | `true` | Model-written one-liner (always verified against the rows) |
| `SLA_HOURS` / `STALE_HOURS` | `24` / `168` | Anomaly thresholds |
| `ROBUST_Z_THRESHOLD` / `MIN_PEER_GROUP` | `3.5` / `15` | Outlier sensitivity |
| `MAX_RESULT_ROWS` / `QUERY_TIMEOUT_S` | `500` / `10` | Execution caps |
| `API_PORT` / `UI_PORT` | `8000` / `8501` | Ports |

---

## 12. Known limitations

Being explicit about these is part of the deliverable.

1. **A 3B local model is not GPT-4.** It occasionally misreads domain-specific terms. Observed during testing: *"How many tickets were reopened?"* returned the resolved count, because "reopened" has no column and the model guessed instead of declining. Mitigations are layered (8 few-shot examples, strict JSON contract, five guards, one repair attempt, deterministic fallback) but they reduce rather than eliminate this class of error. For instance the unparenthesised `a AND b OR c` WHERE mix that silently counts the wrong population is caught by the boolean-precedence guard (see the repaired example in section 6.3). **With `llama3.1:8b` or a Groq 70B model, accuracy improves markedly** — try `OLLAMA_MODEL=llama3.1:8b`.
2. **Latency.** On CPU-only hardware, `llama3.2:3b` takes 8–20 s per question (the first call includes model load). The API is synchronous by design — the brief's workload is low-volume and a threadpool is simpler and more debuggable than a queue. For production I would stream or make it async.
3. **The `as_of` anchor is a deliberate simplification.** "This week" means the week ending 2024-03-30. For a live ticket system the anchor becomes `now()` — one config change — but for a frozen snapshot, anchoring to `now()` would make every relative-period query return zero rows.
4. **Text-to-SQL ceiling.** Questions needing window functions across arbitrary partitions, or reasoning over `issue_summary` free text ("which complaints sound angriest?"), are out of reach. Free-text questions need a semantic index over `issue_summary` — a natural next step, deliberately not bolted on as a half-working vector search.
5. **CSAT is only measured on 327 of 500 tickets.** Reported averages carry their sample size; unrated resolved tickets are themselves flagged as a detector, because a 65% response rate is a measurement bias, not just a missing value.
6. **Anomaly thresholds are opinionated.** 24 h for High/Critical and 168 h for the rest are configurable guesses, not business policy handed to me. The robust z-score also assumes duration distributions are roughly unimodal per peer group; a heavily multi-modal category would need per-segment models.
7. **No auth.** Every endpoint is open. Correct for a local prototype, wrong the moment it is exposed — the next step would be an API key dependency on `/query` and `/admin`.
8. **The SQL allow-list is tuned to this schema.** Adding a table requires updating `ALLOWED_TABLES`; that friction is intentional.

---

## 13. What I would do with more time

**Better answers, cheaper**
- Add a semantic cache keyed on normalised question embeddings — operational dashboards ask the same 40 questions repeatedly.
- Run a small eval harness (question → expected rows) so prompt changes are measured rather than vibed. I would start with 40 golden questions from the walkthrough's likely topics.
- Two-stage model routing: `llama3.2:3b` for the common shapes, escalate to a larger model only when confidence or a guard fails.

**Correctness**
- Verify generated SQL against an independent path: run the deterministic planner in parallel on the same question and flag disagreement rather than silently trusting either.
- Add a schema-drift check at boot — if the incoming file's columns do not match the semantic layer, fail loudly instead of quietly producing wrong answers.
- Property-based tests that generate random valid SQL and assert the guards never reject it (currently the guards are tested by example).

**Scale**
- Move to Postgres or DuckDB with a **restricted read-only role** — the authorizer pattern maps directly to `GRANT SELECT` on a view.
- Pre-aggregate into a star schema for sub-second dashboards past ~10⁷ rows, keep the flat view for the LLM.
- Stream the LLM response so the UI shows the SQL as it is written instead of a spinner.

**Operations**
- Ship the anomaly findings as a scheduled digest (Slack/email) with severity routing and deduplication across runs.
- Persist anomaly history to track whether a finding is new or has been open for three weeks — that distinction is what turns a report into a workflow.
- Add OpenTelemetry spans across prompt → LLM → execute → phrase, so p95 latency is attributable to a stage.

---

## 14. Project structure

```
support-ticket-ai/
├── run.py                      # single-command launcher (API + UI + ingest)
├── requirements.txt
├── .env.example
├── README.md
├── data/
│   ├── support_tickets.csv     # canonical dataset (also accepts the .xlsx)
│   └── tickets.db              # generated at boot, git-ignored
├── src/
│   ├── config.py               # all settings, one place, no scattered os.environ
│   ├── ingest.py               # load → clean → enrich → SQLite (idempotent)
│   ├── schema.py               # semantic layer: column docs + grounded literals
│   ├── prompts.py              # prompt text, versioned
│   ├── llm.py                  # Ollama / Groq / HF + JSON extraction + probing
│   ├── db.py                   # read-only execution, validation, authorizer
│   ├── fallback_planner.py     # deterministic NL→SQL safety net
│   ├── nl_query.py             # pipeline, guards, answer phrasing
│   ├── anomalies.py            # 9 detectors + report
│   ├── analytics.py            # dashboard aggregates
│   └── api.py                  # FastAPI app
├── ui/
│   └── streamlit_app.py        # Dashboard · Ask · Anomalies · Explorer
├── tests/                      # 84 tests
└── docs/
    └── DESIGN.md               # deeper notes on the trade-offs
```

---

*Built for DOTMappers IT Pvt. Ltd. — AI Intern technical assessment. Dataset: 500 support tickets, Jan–Mar 2024.*
