# Design notes

Companion to the README. This is the "why", including the things that did not work
first time and what I changed as a result. Written to be defensible in the
architecture walkthrough rather than to restate the README.

---

## 1. Reframing the problem

The brief asks for four things. The interesting part is that they are not four
features — they are two capabilities with two delivery mechanisms:

| Brief item | What it actually requires |
|---|---|
| Ingest the CSV and make it queryable | A **storage contract** stable enough that generated SQL always has a sane target |
| Answer natural-language questions | **Text-to-SQL with guardrails** — the hard part is not the prompt, it is trust |
| Detect and flag anomalies | **Statistics with an audit trail** — not an LLM opinion |
| REST API *and* UI | **Two consumers of one contract**, which forces the contract to be complete |

So the design centres on two interfaces: a *semantic layer* the model can be held
to, and a *response envelope* both consumers can rely on. Everything else is
plumbing.

---

## 2. Text-to-SQL vs. intent classification vs. fixed endpoints

Three viable architectures, evaluated against "the evaluator will use their own
queries":

| Approach | Handles unseen questions | Failure mode | Verdict |
|---|---|---|---|
| **Intent classifier** → templated SQL | No. Fails the moment the question is phrased outside the training set | Silent: routes to the nearest intent and answers a different question | Rejected |
| **Function calling / tool use** → pre-built query functions | Partially | Every new question shape needs a new tool; a 3B local model calls tools unreliably | Rejected |
| **Free-form text-to-SQL** with validation | Yes | Can emit invalid, unsafe or subtly-wrong SQL | **Chosen**, with four guards and a deterministic fallback |

Text-to-SQL is the only option that composes. The cost is that correctness can no
longer be assumed — which is why roughly a third of the NL pipeline is validation
rather than generation.

---

## 3. Failure modes I actually hit, and what I changed

These are from real runs against `llama3.2:3b`, not hypotheticals. Each one is now
a guard or a test.

### 3.1 Invented filter — the dangerous one

> **Q:** *"How many unresolved High or Critical tickets are older than 24 hours?"*
> **SQL:** `... WHERE priority_rank >= 3 AND is_unresolved = 1 AND created_month = '2024-03'`
> **A:** 34 ❌ (correct: 80)

Valid SQL. Plausible number. Completely wrong, because the model added a month
filter nobody asked for. **No amount of prompt engineering fixed this reliably** —
rule 13 ("add only the filters the question asks for") reduced it but did not
eliminate it.

**Fix:** `_unsupported_filters()` — every column appearing in the `WHERE` clause
must be justified by a word in the question (`created_month` ← "month", "march",
"this", "quarter", …). Unjustified filters raise a `QueryError` that feeds the
existing repair loop. Observed result: attempt 1 rejected, attempt 2 returns 80.

This is the single highest-value guard in the system. It catches the class of error
that automated evaluation misses, because the output looks fine.

### 3.2 Inverted sort — the embarrassing one

> **Q:** *"Which category has the slowest average first response time?"*
> **SQL:** `... ORDER BY avg_response_time ASC LIMIT 1`
> **A:** General (2.58 h) ❌ (correct: Technical, 2.67 h)

Forgetting a superlative's direction is a classic small-model error, and the
answer is indistinguishable from a correct one.

**Fix:** `_direction_mismatch()` maps "slowest/longest/highest/most/…" to `DESC`
and "fastest/shortest/lowest/least/…" to `ASC`, then compares against the query's
actual `ORDER BY`.

One implementation trap worth recording: the first version used substring tests,
and `"lowest" in "slowest"` is `True` — so both directions looked present and the
check silently disabled itself. It now uses word-boundary regexes, and there is a
regression test for exactly that pair.

### 3.3 Hallucinated commentary

> 34 rows returned. Model wrote: *"There are 9 Critical tickets that were not
> resolved within 12 hours."*

The answer itself was computed correctly in Python; only the decorative sentence
lied. **Fix:** `_is_grounded()` strips dates and IDs from the commentary, then
requires every remaining number to match a value the database returned (within
rounding tolerance). Ungrounded text is discarded and the response states why.

I chose to keep the feature with verification rather than delete it: a verified
one-line takeaway is genuinely useful, and the check makes the failure visible
instead of invisible.

### 3.4 Malformed JSON

Roughly one call in ten wrapped the object in prose or a code fence. **Fix:**
`extract_json_object()` tries a direct parse, then a code-fence strip, then a
balanced-brace scan; `_extract_sql_from_text()` is the final fallback for a bare
`SELECT`. The pipeline degrades through five levels before giving up.

### 3.5 Model not found (404)

`ollama pull llama3.2` stores the tag `llama3.2:3b`. Calling the API with the bare
name 404s, and the probe's original base-name comparison said "available", so the
failure only appeared at generation time. **Fix:** the probe *resolves* the
configured name to an installed tag and rewrites `self.model`.

---

## 4. Anomaly detection: why MAD

The naive approach — mean ± 3σ — fails on this exact dataset. Resolution times
have mean 19.2 h and σ 20.0 h, driven by a right tail up to 119.7 h. Against that
σ, the worst offender is only ~5σ out, and the 95th percentile (60 h) sits within
2σ. Anomalies mask themselves by inflating the very statistic used to find them.

The median-absolute-deviation score fixes this:

```
z = (x − median) / (1.4826 × MAD)
```

Breakdown on the real data: median 12.0 h, so the same 119.7 h ticket scores far
beyond the 3.5 threshold and is flagged with its peer group attached.

Three fallbacks were needed in practice:

1. **MAD = 0** (more than half the values identical) → use the IQR, then the
   population σ.
2. **Peer group too small** → smaller than `MIN_PEER_GROUP` (15), fall back to the
   global distribution rather than compute a meaningless per-group z-score.
3. **σ = 0** → return zeros instead of dividing by zero.

All three are unit-tested (`tests/test_anomalies.py`).

Peer grouping is `category × priority` because duration distributions are
priority-dependent: a 40-hour Low ticket is pathological, a 40-hour Critical ticket
is normal.

**Why not let the LLM decide what is anomalous?** Two reasons. It cannot see all
500 rows at once, and its thresholds would drift between runs. A reviewer asking
"why was this flagged?" deserves an answer with a number in it.

---

## 5. Why one flat table with derived columns

Two alternatives were considered:

- **Normalised star schema** (tickets, agents, categories, statuses). Correct for a
  warehouse; actively harmful here. Every dimension means a `JOIN` the model has to
  get right, and join errors are the second-biggest source of bad text-to-SQL after
  invented filters.
- **Views on top of a raw table.** Nearly right, but adds a naming decision for the
  model to get wrong.

The dataset is a static 500-row snapshot with 12 agents and 3 categories. A single
denormalised table with pre-computed derived columns is the smallest surface that
still answers every question, and it lets the semantic layer document exactly 24
columns instead of 24 plus four joins.

Derived columns are computed once at ingest rather than per query, which also makes
`age_hrs` and `sla_breached` **consistent between the SQL path and the anomaly
engine**. Two implementations of "older than 24 hours" would eventually disagree.

---

## 6. The `as_of` decision

The data ends 2024-03-30. Wall-clock `now()` is years later. Two choices:

| Anchor | "This month" | "Tickets older than 24h" | Verdict |
|---|---|---|---|
| `now()` | 0 rows — technically true, useless | all 173 unresolved tickets | Reject |
| `MAX(created_at)` | March 2024 — what the user meant | 173, with meaningful ages | **Chosen** |

The anchor is injected into the prompt as authoritative, exposed in `/health` and
`/schema`, and stated in every response. The honest limitation is documented: a
question about "right now" is answered as at the end of the snapshot.

---

## 7. Things I deliberately did not build

| Rejected | Why |
|---|---|
| **LangChain / LlamaIndex** | The pipeline is ~400 lines of explicit code. A framework would hide the retry, the guards and the fallback — precisely the parts a reviewer needs to read. Adds dependency risk for zero capability. |
| **Vector search over `issue_summary`** | 26 distinct summaries across 500 rows. An embedding index here would be theatre. The right fix is a `LIKE` filter plus, at real scale, a proper semantic index — noted as future work rather than faked. |
| **Fine-tuning** | Not enough data, and a prompt + guard layer is debuggable in an afternoon. |
| **Async LLM calls** | The workload is one question at a time. FastAPI runs sync endpoints in a threadpool, so blocking HTTP cannot stall the loop. Async buys nothing until there is concurrency to serve. |
| **Docker Compose** | The brief allows `uvicorn main:app`; `python run.py` is one command with no image pull and no volume-mount confusion on Windows. |
| **Auth** | A local prototype with no PII. Listed as the first thing to add before exposure. |

---

## 8. If I were reviewing this submission

Things I would ask, and the answers:

1. **"How do you know the answers are right?"** — Because the numbers are computed
   from returned rows, the guards are tested, and `pytest` pins all five brief
   queries. Then I would point at limitation 1 and say: a 3B model still makes
   domain-vocabulary mistakes, which is why the guards exist and why an eval set is
   the next investment.
2. **"What breaks first at 100× the data?"** — `age_hrs` is materialised per row, so
   ingest becomes a batch job and `pending_hrs` must be computed at query time
   against `now()`. Then SQLite → Postgres with a read-only role, and the flat table
   → a view over a star schema.
3. **"What is the weakest part?"** — The deterministic fallback's vocabulary. It
   covers the shapes an operations team uses, but it is a finite grammar, and it
   will refuse questions the LLM path handles fine.
4. **"Why keep the fallback at all if the LLM is the requirement?"** — Because the
   requirement is a *working system*, and "the model was rate-limited" is not an
   acceptable answer for a support dashboard at 3 a.m. The fallback is labelled in
   every response so nobody mistakes its output for a model's.
