# Text-to-SQL Agent

A natural-language-to-SQL agent with schema-aware prompting, query validation,
self-correction, and a benchmark-based evaluation harness. Built as a
portfolio project to demonstrate LLM orchestration, prompt engineering, and
production-grade guardrails — not a commercial product.

See [`PRD.md`](./PRD.md) for the full product requirements this was built against.

## Status

Core pipeline (weeks 1–2 of the PRD's milestones) is implemented and unit-
verified. **Not yet done:** the Spider evaluation harness (`evaluate.py`,
week 3) and the Streamlit UI (`app.py`, week 4). See `TASKS.md` for what's
left.

## Architecture

```
User question
   → Schema extraction (cached)                    schema.py
   → Schema pruning (LLM table selection)           retriever.py (FR-2)
   → Few-shot retrieval (embedding similarity)       retriever.py (FR-3)
   → LLM SQL generation                              generator.py
   → Validation (sqlglot: SELECT-only, parse, LIMIT) validator.py
   → Execute (read-only connection, timeout)         executor.py
   → On error: re-prompt with error, retry (≤3)      agent.py (orchestrates all of the above)
   → Format results → UI
```

Every stage is logged to `logs/run_log.jsonl` (one line per event, grouped by
a `run_id`) for observability and retry-trace reconstruction.

## Safety

Two independent layers enforce read-only behavior, per the PRD's non-goal of
supporting writes:

1. **`validator.py`** rejects any parsed statement that isn't a `SELECT`
   (via `sqlglot`), plus a keyword blocklist as defense in depth, plus
   rejection of stacked/multi-statements.
2. **`executor.py`** opens the SQLite connection with `mode=ro` at the OS/DB
   level, so even if validation were ever bypassed, a write physically cannot
   succeed. Verified: `DELETE FROM Artist ...` against this connection fails
   with `attempt to write a readonly database`, independent of the validator.

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env   # then add your OPENAI_API_KEY
```

The Chinook sample database is already at `data/chinook.sqlite`.

## Usage (CLI, for now)

```bash
python3 agent.py "How many artists are there?"
```

## Design decisions / judgment calls made while scaffolding

These resolve items the PRD left open (section 15) or underspecified (FR-2,
FR-3), so they're documented here rather than left implicit in the code:

- **LLM provider:** OpenAI API (`gpt-4o-mini` default), not Ollama — faster
  to get a working pipeline; swapping providers is isolated to
  `llm_client.py`.
- **Schema pruning (FR-2):** implemented as an LLM table-selection call
  rather than embedding similarity, since Chinook/Spider schemas are small
  enough for one call to reliably pick relevant tables, and it keeps C2 (schema
  pruning) and C3 (few-shot) in the eval using genuinely different techniques
  rather than both being "embeddings over different things."
- **Few-shot retrieval (FR-3):** embedding similarity (`text-embedding-3-small`)
  with local cosine similarity — no vector DB needed at this scale.
- **Few-shot example provenance:** `data/fewshot_examples.json` is a small
  hand-written Chinook-specific store for the CLI/demo. For the Spider eval
  (not yet built), the few-shot store **must** be built from Spider's
  *train* split only — using dev-split examples would leak benchmark signal
  into C3/C4 and invalidate the accuracy numbers (flagged in the PRD's own
  risk table).
- **Column-existence validation (FR-5):** intentionally lenient — flags a
  column name that doesn't exist *anywhere* in the pruned schema, rather than
  trying to resolve which table a bare column belongs to. A full binder would
  false-positive on legitimate aliasing/joins; this still catches hallucinated
  column names, which is the actual failure mode being guarded against.
- **Query timeout:** implemented with `SIGALRM`, which is Unix-only. Fine for
  a local Streamlit demo; would need a different mechanism (e.g. a thread
  with a hard deadline) for any deployment target other than Linux/macOS.

## What's left (see TASKS.md for the live list)

- `evaluate.py` — Spider dev-set harness, execution-accuracy scoring,
  C1–C4 results table, failure-category breakdown.
- `app.py` — Streamlit UI (question input, collapsible SQL, results table,
  retry trace).
- Architecture diagram image + demo GIF for this README.
