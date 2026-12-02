# PRD: Text-to-SQL Agent

## 1. Overview

**Product:** A natural-language-to-SQL agent that lets users query a relational database using plain English, with schema-aware prompting, query validation, self-correction, and a rigorous evaluation harness.

**Purpose:** Portfolio project demonstrating LLM orchestration, prompt engineering, evaluation methodology, and production-grade guardrails. Not a commercial product — success is measured by evaluation quality and engineering rigor, not user count.

**Author:** Olan Siallagan
**Status:** In progress
**Target completion:** 4 weeks part-time

---

## 2. Problem Statement

Non-technical users cannot query databases without knowing SQL. Naive LLM approaches (one-shot prompt with full schema) fail on: large schemas that overflow context, ambiguous column names, join errors, and syntax errors. They also pose safety risks (destructive queries) and have no way to measure whether they actually work.

This project builds a text-to-SQL agent that addresses these problems and **proves** its quality with a benchmark-based evaluation.

---

## 3. Goals

### Primary goals
- G1: Convert natural-language questions into executable SQL over a relational database with high execution accuracy.
- G2: Achieve measurable, reproducible evaluation on a public benchmark (Spider, optionally BIRD).
- G3: Demonstrate a robust pipeline: schema retrieval → generation → validation → execution → self-correction.
- G4: Enforce safety guardrails so only read-only queries are ever executed.

### Non-goals
- Not building a production multi-tenant SaaS.
- Not supporting write operations (INSERT/UPDATE/DELETE).
- Not supporting multi-turn conversation in v1 (stretch goal).
- Not training a model from scratch.

---

## 4. Target Users

- **Portfolio reviewer / hiring manager:** wants to see engineering depth, eval rigor, and clear documentation.
- **Demo user (you):** wants to ask questions over a sample database and see SQL + results.

---

## 5. Success Metrics

| Metric | Target |
|---|---|
| Execution accuracy on Spider dev set | ≥ 70% |
| Improvement over zero-shot baseline | ≥ +15 percentage points |
| Self-correction recovery rate (errors fixed on retry) | ≥ 50% of failed queries |
| Unsafe queries blocked | 100% of non-SELECT attempts |
| Repo has working README + demo | Yes |
| Reproducible eval (one command) | Yes |

---

## 6. Scope

### In scope (v1)
- SQLite database (sample DB: Chinook or a custom schema)
- Single-turn question → SQL → results
- Schema pruning (retrieve relevant tables/columns)
- Few-shot example retrieval
- SQL validation via `sqlglot` (SELECT-only, parse check)
- Self-correction loop on execution/syntax errors (max 3 retries)
- Streamlit UI showing question, generated SQL, results, retry trace
- Evaluation harness on Spider dev set with execution accuracy
- README with architecture diagram, eval results table, failure analysis

### Out of scope (v1) — stretch goals
- Multi-turn / follow-up questions
- Answer synthesis (natural-language summary of results)
- BIRD benchmark
- PostgreSQL / Docker deployment
- Cost & latency tracking

---

## 7. Functional Requirements

### FR-1: Schema extraction
- Extract tables, columns, types, primary/foreign keys from the DB.
- Serialize schema into a compact prompt-friendly format.

### FR-2: Schema pruning
- Given a user question, retrieve only relevant tables (embedding similarity or LLM table-selection step).
- If retrieval returns too few tables, fall back to full schema with a warning.

### FR-3: Few-shot retrieval
- Maintain a store of (question, SQL) example pairs.
- Retrieve top-k similar examples to include in the prompt.

### FR-4: SQL generation
- Send pruned schema + examples + question to the LLM.
- Return a single SQL statement.

### FR-5: SQL validation
- Parse with `sqlglot`.
- Reject any statement that is not `SELECT`.
- Enforce row limit (e.g., append `LIMIT 100` if absent).
- Reject queries referencing nonexistent tables/columns (best-effort).

### FR-6: Execution
- Execute validated SQL against a **read-only** DB connection.
- Apply query timeout (e.g., 10s).
- Capture results or error messages.

### FR-7: Self-correction
- On execution/syntax error, re-prompt the LLM with the error message and previous SQL.
- Retry up to 3 times.
- Return final SQL + results + full retry trace.

### FR-8: UI
- Streamlit app: question input, generated SQL (collapsible), results table, retry trace, error messages.

### FR-9: Evaluation harness
- Load Spider dev set (question, gold SQL, DB).
- Run the agent end-to-end per question.
- Compute **execution accuracy** (compare result sets, not SQL strings).
- Output a results table + failure breakdown by category.

---

## 8. Non-Functional Requirements

- **Safety:** DB user is read-only at the database level (not just prompt-level).
- **Reproducibility:** Eval runs with a single command; pinned dependencies; documented LLM model + temperature.
- **Observability:** Log every prompt, response, validation outcome, and retry to a local file (and optionally Langfuse).
- **Cost control:** Cap retries; log token usage per query.
- **Latency:** Each query completes in < 30s on average (documented, not enforced hard).

---

## 9. Architecture

```
User question
   → Schema extraction (cached)
   → Schema pruning (retrieve relevant tables)
   → Few-shot retrieval (similar Q→SQL pairs)
   → LLM SQL generation
   → Validation (sqlglot: SELECT-only, parse, LIMIT)
   → Execute (read-only, timeout)
   → On error: re-prompt with error, retry (≤3)
   → Format results → UI
```

**Components:**
- `schema.py` — extraction & serialization
- `retriever.py` — schema pruning + few-shot retrieval
- `generator.py` — LLM calls
- `validator.py` — sqlglot checks
- `executor.py` — read-only execution + timeout
- `agent.py` — orchestrates the loop
- `evaluate.py` — benchmark runner
- `app.py` — Streamlit UI

---

## 10. Tech Stack

| Layer | Choice |
|---|---|
| Language | Python 3.10+ (tested on Python 3.10.11) |
| LLM | OpenAI API (or Ollama: Llama 3.1 / Qwen2.5-Coder) |
| DB | SQLite (v1); PostgreSQL (stretch) |
| SQL parsing | `sqlglot` |
| Orchestration | Plain Python (refactor to LangGraph if needed) |
| UI | Streamlit |
| Eval | Spider dev set |
| Tracing | Local JSONL logs (Langfuse optional) |
| Packaging | `uv` or `pip` + `requirements.txt` |

---

## 11. Evaluation Plan

**Benchmark:** Spider dev set (primary). BIRD (stretch).

**Metric:** Execution accuracy — run generated SQL and gold SQL against the same DB, compare result sets (order-insensitive unless `ORDER BY` present).

**Configurations to report:**

| Config | Description |
|---|---|
| C1: Zero-shot | Full schema, no examples, no retry |
| C2: + schema pruning | C1 + relevant-table retrieval |
| C3: + few-shot | C2 + example retrieval |
| C4: + self-correction | C3 + retry loop |

**Deliverable:** Results table in README + failure analysis categorizing the remaining errors (wrong joins, ambiguous columns, aggregation mistakes, schema-linking errors).

**Implementation status:** `evaluate.py` supports Spider's `question` / `query` / `db_id` records, per-database SQLite execution, and a separate `train_spider.json` few-shot source. The full 1,034-question dev split has been run with C1–C4 using Ollama `qwen2.5-coder:7b`; results and heuristic query-shape failure summaries are reported in README. The Spider archive is not committed. C2 reached 74.2% execution accuracy against the 73.0% C1 baseline, so the PRD's +15 percentage-point improvement target remains unmet.

---

## 12. Milestones

| Week | Deliverable |
|---|---|
| 1 | Working one-shot pipeline on SQLite; prompt logging |
| 2 | Schema pruning + few-shot + validation + self-correction |
| 3 | Eval harness on Spider; results table across C1–C4 |
| 4 | Streamlit UI, README, failure analysis, demo GIF |

**Milestone status:** Deliverables for milestones 1–4 are implemented, including the milestone 4 demo GIF at `docs/demo.gif`. The project remains in progress because the Spider execution-accuracy target of +15 percentage points over C1 has not been met (best measured gain: +1.2 points).

---

## 13. Risks & Mitigations

| Risk | Mitigation |
|---|---|
| LLM generates unsafe queries | Read-only DB user + `sqlglot` SELECT-only check |
| Eval is slow / expensive | Sample subset first; cache schema; cap retries |
| Schema overflow on large DBs | Pruning; fallback to full schema only when needed |
| Inconsistent LLM outputs | Temperature 0; structured output format |
| Benchmark overfitting via few-shot | Keep few-shot examples from train split, eval on dev |

---

## 14. Deliverables

- Public GitHub repo with clean structure
- `README.md` with: problem, architecture diagram, eval results table, failure analysis, how-to-run, demo GIF
- Reproducible eval script (`make eval` or `python evaluate.py`)
- Streamlit demo (local; optional hosted link)

---

## 15. Open Questions

- Use OpenAI API or local Ollama model? (Cost vs. reproducibility)
- Spider-only, or add BIRD for a stronger eval story?
- Add multi-turn in v1 or defer to stretch?
