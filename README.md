# Text-to-SQL Agent

A natural-language-to-SQL agent for SQLite with foreign-key-aware schema pruning, few-shot retrieval, AST-based SQL validation, cross-platform read-only execution with timeout, self-correction retries, structured JSONL observability, a benchmark harness, and a Streamlit UI.

See [`PRD.md`](./PRD.md) for the original product requirements.

## Architecture & Workflow

```mermaid
flowchart LR
    Q[User Question] --> S[Schema Extraction<br/>schema.py]
    S --> P[FK-Aware Schema Pruning<br/>retriever.py]
    P --> F[Few-Shot Retrieval<br/>retriever.py]
    F --> G[SQL Generation<br/>generator.py]
    G --> V[AST Validation & LIMIT<br/>validator.py]
    V -->|Invalid| R{Retries Left?}
    V -->|Valid| E[Read-Only SQLite Execution<br/>executor.py]
    E -->|SQL/Timeout Error| R
    R -->|Yes| G
    R -->|No| Out[Result + Trace<br/>agent.py / app.py]
    E -->|Success| Out
```

Every stage is recorded per `run_id` in `logs/run_log.jsonl` via thread-safe JSONL logging (`logger.py`).

## Module Overview

| Module | Responsibility |
| --- | --- |
| [`config.py`](./config.py) | Central typed config, provider resolution (`ollama`, `gemini`, `openai`, `auto`), and startup validation (`validate_config`). |
| [`llm_client.py`](./llm_client.py) | Unified LLM & embedding wrapper supporting Ollama (OpenAI-compatible), Google Gemini (`google-genai`), OpenAI, and deterministic local embeddings. |
| [`schema.py`](./schema.py) | Extracts tables, columns, primary keys, and foreign keys from SQLite into `CREATE TABLE` DDL prompts. |
| [`retriever.py`](./retriever.py) | LLM table selection + foreign-key graph shortest-path bridge/junction table expansion (`prune_schema_detailed`) and cosine-similarity few-shot retrieval (`FewShotStore`). |
| [`generator.py`](./generator.py) | Prompt construction and fence-stripping for initial SQL generation and error-guided regeneration. |
| [`validator.py`](./validator.py) | `sqlglot` AST validation: enforces single `SELECT` (or set-op) statement, rejects DML/DDL/command AST nodes, checks schema tables/columns (allowing CTEs & `SELECT` aliases), and enforces `LIMIT`. |
| [`executor.py`](./executor.py) | Opens SQLite in `mode=ro` URI mode and enforces cross-platform wall-clock timeouts via `Connection.set_progress_handler()`. |
| [`agent.py`](./agent.py) | Single orchestration entrypoint (`TextToSQLAgent`) shared by CLI, Streamlit UI, and `evaluate.py`. |
| [`logger.py`](./logger.py) | Thread-safe append-only JSONL event logger with per-stage timing and token usage (never logs API keys). |
| [`evaluate.py`](./evaluate.py) | Ablation benchmark (`C1`–`C4`), execution accuracy, self-correction recovery rate, unsafe-query blocking rate, latency, and CSV/JSON export. |
| [`app.py`](./app.py) | Streamlit interactive demo UI. |

## Safety Guardrails

1. **AST-level validation ([`validator.py`](./validator.py)):** Uses `sqlglot.parse` so valid string literals containing semicolons or SQL keywords (e.g., `SELECT ';' AS example;`) are permitted, while multi-statement payloads (`SELECT 1; DROP TABLE Artist;`) and non-`SELECT` AST nodes (`Insert`, `Update`, `Delete`, `Drop`, `Alter`, `Create`, `Pragma`, `Attach`, `Command`, etc.) are rejected.
2. **Database-level read-only enforcement ([`executor.py`](./executor.py)):** Connects using `file:...?mode=ro`, so SQLite physically refuses any write (`attempt to write a readonly database`).
3. **Cross-platform timeout ([`executor.py`](./executor.py)):** Uses SQLite's `Connection.set_progress_handler()` to abort runaway queries after `QUERY_TIMEOUT_SECONDS` on Windows, Linux, and macOS.

## Setup

**Requirements:** Python 3.10+ (tested on Python 3.10.11).

```powershell
pip install -r requirements.txt
copy .env.example .env
```

### Supported LLM Providers

Configure `LLM_PROVIDER` in `.env` (see [`.env.example`](./.env.example)):

- **Local via Ollama (`LLM_PROVIDER=ollama`, default):**
  Requires [Ollama](https://ollama.com/) running at `OLLAMA_BASE_URL=http://localhost:11434/v1` with a pulled model (e.g., `ollama pull qwen2.5-coder:7b`). Uses `OLLAMA_EMBEDDING_MODEL=local` (no external API needed).
- **Google Gemini (`LLM_PROVIDER=gemini`):**
  Set `GEMINI_API_KEY`, `GEMINI_GENERATION_MODEL=gemini-3.8-flash`, and `GEMINI_EMBEDDING_MODEL=gemini-embedding-001`.
- **OpenAI (`LLM_PROVIDER=openai`):**
  Set `OPENAI_API_KEY`, `OPENAI_GENERATION_MODEL=gpt-4o-mini`, and `OPENAI_EMBEDDING_MODEL=text-embedding-3-small`.

## Usage

### 1. CLI

```powershell
python agent.py "How many artists are there?"
python agent.py "What are the top 5 best-selling genres by total quantity of tracks sold?"
```

### 2. Streamlit Web UI

```powershell
streamlit run app.py
```

### 3. Automated Tests

```powershell
pytest -v
```

### 4. Benchmark Evaluation

`eval/chinook_eval.json` contains 10 held-out Chinook questions separate from `data/fewshot_examples.json` (no data leakage).

```powershell
python evaluate.py --configs C1 C4
```

Outputs are saved to `eval/results.csv` and `eval/results.json`.

#### Measured Benchmark Results (`ollama` / `qwen2.5-coder:7b`, 10 held-out Chinook questions)

| Config | Description | Execution Accuracy | Error Rate | Unsafe Blocking Rate | Avg Latency |
| --- | --- | --- | --- | --- | --- |
| `C1` | Baseline (full schema, no few-shot, 0 retries) | 90.0% (9/10) | 10.0% | 100.0% (10/10) | 1289.1 ms |
| `C4` | Full Agent (FK pruning + few-shot + retries) | 90.0% (9/10) | 0.0% | 100.0% (10/10) | 954.7 ms |

## Known Limitations

- **SQLite-focused:** Schema extraction (`PRAGMA`) and `set_progress_handler` timeout target SQLite; other dialects would require a DB adapter.
- **Lenient column existence check:** `validator.py` checks whether column names exist anywhere in the pruned schema (or as query aliases) rather than full table-qualified binding, relying on SQLite execution + self-correction to catch ambiguous column errors.
- **Benchmark scope:** The bundled evaluation set (`eval/chinook_eval.json`) covers 10 Chinook queries; larger Spider dev-set evaluations require downloading the Spider dataset separately.
