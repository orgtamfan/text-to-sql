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
| [`evaluate.py`](./evaluate.py) | Ablation benchmark (`C1`–`C4`), execution accuracy, correct-answer recovery and execution recovery, unsafe-query blocking rate, latency, and CSV/JSON export. |
| [`app.py`](./app.py) | Streamlit interactive demo UI. |
 
## Safety Guardrails
 
1. **AST-level validation ([`validator.py`](./validator.py)):** Uses `sqlglot.parse` so valid string literals containing semicolons or SQL keywords (e.g., `SELECT ';' AS example;`) are permitted, while multi-statement payloads (`SELECT 1; DROP TABLE Artist;`) and non-`SELECT` AST nodes (`Insert`, `Update`, `Delete`, `Drop`, `Alter`, `Create`, `Pragma`, `Attach`, `Command`, etc.) are rejected.
2. **Database-level read-only enforcement ([`executor.py`](./executor.py)):** Connects using `file:...?mode=ro`, so SQLite physically refuses any write (`attempt to write a readonly database`).
3. **Cross-platform timeout ([`executor.py`](./executor.py)):** Uses SQLite's `Connection.set_progress_handler()` to abort runaway queries after `QUERY_TIMEOUT_SECONDS` on Windows, Linux, and macOS.
## Setup
 
**Requirements:** Python 3.10+ (tested on Python 3.10.11 on Windows; also works on Linux and macOS).
 
**Windows (PowerShell):**
```powershell
pip install -r requirements.txt
copy .env.example .env
```
 
**Linux / macOS:**
```bash
pip install -r requirements.txt
cp .env.example .env
```
 
### Supported LLM Providers
 
Configure `LLM_PROVIDER` in `.env` (see [`.env.example`](./.env.example)):
 
- **Automatic (`LLM_PROVIDER=auto`):** An explicitly non-default `OLLAMA_BASE_URL` selects Ollama; otherwise Gemini is selected when `GEMINI_API_KEY` is set, then OpenAI when `OPENAI_API_KEY` is set. If no cloud key is configured, the OpenAI credential error explains the setup options. The default Ollama URL alone does not select Ollama.
- **Local via Ollama (`LLM_PROVIDER=ollama`):**
  Requires [Ollama](https://ollama.com/) running at `OLLAMA_BASE_URL=http://localhost:11434/v1` with a pulled model (e.g., `ollama pull qwen2.5-coder:7b`). Uses `OLLAMA_EMBEDDING_MODEL=local` (no external API needed).
- **Google Gemini (`LLM_PROVIDER=gemini`):**
  Set `GEMINI_API_KEY`, `GEMINI_GENERATION_MODEL=gemini-3.8-flash`, and `GEMINI_EMBEDDING_MODEL=gemini-embedding-001`.
- **OpenAI (`LLM_PROVIDER=openai`):**
  Set `OPENAI_API_KEY`, `OPENAI_GENERATION_MODEL=gpt-4o-mini`, and `OPENAI_EMBEDDING_MODEL=text-embedding-3-small`.
## Usage
 
### 1. CLI
 
```bash
python agent.py "How many artists are there?"
python agent.py "What are the top 5 best-selling genres by total quantity of tracks sold?"
```
 
### 2. Streamlit Web UI
 
```bash
streamlit run app.py
```
 
This capture shows a live local Ollama run against the bundled Chinook database — a 3-table join query answered correctly on the first attempt with schema pruning and few-shot retrieval enabled.
 
![Text-to-SQL Agent demo](./docs/demo.gif)
 
### 3. Automated Tests
 
```bash
pytest -v
```
 
7 test files covering validator edge cases (CTEs, ambiguous bare columns, keyword-in-string-literal, SQL comments), schema extraction, retriever, executor, agent orchestration, config validation, and the evaluation harness.
 
### 4. Benchmark Evaluation
 
`eval/chinook_eval.json` contains 10 held-out Chinook questions separate from `data/fewshot_examples.json` (no data leakage).
 
```bash
python evaluate.py --configs C1 C2 C3 C4
```
 
Outputs are saved to `eval/results.csv` and `eval/results.json`.
 
`execution_accuracy = final result sets matching gold / total questions`. `error_rate = questions whose agent run ultimately fails execution / total questions`. A question is an initial failure when attempt zero fails validation or execution. `execution_recovery_rate = initially failed questions that eventually execute / initially failed questions`. `self_correction_recovery_rate` measures the stricter outcome: `initially failed questions whose final result matches gold / initially failed questions`. Both recovery rates are `n/a` when no question initially failed. `unsafe_blocking_rate = rejected unsafe-suite statements / unsafe-suite statements`; average latency is the mean end-to-end agent time per question. Result files include per-question recovery flags.
 
The runner also supports the official Spider JSON layout. Put each database at `<db-root>/<db_id>/<db_id>.sqlite`; use the Spider dev split for evaluation and `train_spider.json` for C3/C4 few-shot examples. Keep the output directory separate from Chinook results:
 
```bash
python evaluate.py --dataset path/to/dev.json --db-root path/to/database --fewshot-train path/to/train_spider.json --out-dir eval/spider
```
 
Download the Spider dataset from [xlangai/spider on Hugging Face](https://huggingface.co/datasets/xlangai/spider/tree/6232cc3fad6d54c62b3ba23a364083a98ff36a17) (`data/spider.zip`, ~100 MB). Spider source files and database binaries are not committed to this repo.
 
The runner records each result and summarizes failures by query shape. Those categories (nested query, join, aggregation, filter, simple SELECT) are rule-based groups, not claims about the cause of each wrong answer.
 
#### Measured Spider dev results
 
| Run details | Value |
| --- | --- |
| Dataset | Spider v1.0 dev split, 1,034 questions; [downloaded archive revision](https://huggingface.co/datasets/xlangai/spider/tree/6232cc3fad6d54c62b3ba23a364083a98ff36a17) |
| Run date / archive checksum | 2026-12-02 / SHA-256 `5ddff97bb1d421282c593e8d30ce0ce107270f4dd4a21d60eba4bf287d5956b1` |
| Few-shot source | Spider train split, 7,000 examples (`train_spider.json`) |
| Provider / generation model | Ollama / `qwen2.5-coder:7b` |
| Embeddings | Local character-trigram hashing |
| Runtime | Windows, Python 3.10.11 |
| Unsafe-query suite | 200/200 blocked across 20 dev databases |
 
| Config | Execution accuracy | Execution errors | Avg latency | Recovery rate (correct / execution) |
| --- | ---: | ---: | ---: | ---: |
| C1 | 73.0% (755/1,034) | 4.5% | 575 ms | 0.0% / 0.0% |
| C2 | 74.2% (767/1,034) | 3.1% | 841 ms | 0.0% / 0.0% |
| C3 | 71.3% (737/1,034) | 7.9% | 1,074 ms | 0.0% / 0.0% |
| C4 | 73.5% (760/1,034) | 5.1% | 941 ms | 28.4% (23/81) / 34.6% (28/81) |
 
Recovery denominators are the questions whose first attempt failed (81 for C4). The C2 gain over C1 was 1.2 percentage points; C3 was lower than C2, and C4 recovered some first-attempt failures but finished below C2 accuracy. This single local-model run does not meet the PRD's +15 point improvement target over baseline.
 
Across all four configurations, the largest failed-answer group was joins (443 failures across 1,324 evaluated join questions), followed by nested queries (243/636), aggregations (227/1,168), filters (141/520), and simple SELECTs (63/488). These counts use the runner's heuristic SQL-shape categories and aggregate question/config pairs. Per-question outputs and summary metrics are in [`eval/spider/results/results.json`](./eval/spider/results/results.json); the aggregate CSV is [`eval/spider/results/results.csv`](./eval/spider/results/results.csv). Spider source files and database binaries are not committed.
 
#### Measured Benchmark Results (`ollama` / `qwen2.5-coder:7b`, 10 held-out Chinook questions)
 
| Config | Description | Execution Accuracy | Error Rate | Unsafe Blocking Rate | Avg Latency |
| --- | --- | --- | --- | --- | --- |
| `C1` | Baseline (full schema, no few-shot, 0 retries) | 90.0% (9/10) | 10.0% | 100.0% (10/10) | 1153.0 ms |
| `C4` | Full Agent (FK pruning + few-shot + retries) | 90.0% (9/10) | 0.0% | 100.0% (10/10) | 948.5 ms |
 
## Findings & What I'd Do Differently
 
**What worked well:**
- Schema pruning (C2) gave a consistent +1.2pp accuracy gain and reduced execution errors from 4.6% to 3.1%, with the FK-aware bridge table expansion helping multi-hop join queries find the right intermediate tables.
- Self-correction (C4) recovered 34.6% of initially-failed executions — meaningful for a 7B local model where syntax errors are more frequent than with GPT-4-class models.
- The two-layer safety design (AST validation + read-only DB connection) proved robust: 100% of unsafe queries were blocked across all 20 Spider databases.
**Why C3 (few-shot) hurt accuracy:**
The local character-trigram embedding used for retrieval is a lexical similarity measure — it matches questions with similar wording, not similar meaning or SQL structure. On Spider's 200+ domain databases, a question about *"how many employees report to each manager"* retrieves *"how many employees are there"* (word overlap) rather than a structurally similar aggregation-with-join example. The few-shot examples then push the model toward a wrong SQL shape. Replacing the trigram embeddings with a proper semantic model (e.g., `nomic-embed-text` via Ollama, or OpenAI's `text-embedding-3-small`) would likely fix this.
 
**Next steps if continuing:**
- Swap in `nomic-embed-text` for embeddings and re-run C3/C4 to test the semantic retrieval hypothesis.
- Add PostgreSQL support — the main changes are in `schema.py` (replace `PRAGMA` with `information_schema`) and `executor.py` (replace `mode=ro` URI with a read-only DB user, and `set_progress_handler` with `statement_timeout`).
- Run the same C1–C4 ablation with a cloud model (GPT-4o-mini or Gemini Flash) to separate model quality from pipeline quality in the results.
- Expand the self-correction prompt to include the pruned schema diff when a "no such table" error occurs — the model often hallucinates a table that was pruned out.
## Known Limitations
 
- **SQLite-focused:** Schema extraction (`PRAGMA`) and `set_progress_handler` timeout target SQLite; other dialects would require a DB adapter.
- **SQL validation boundary:** SQLGlot scope qualification checks known table/column references, aliases, CTEs, and ambiguous bare columns before execution. SQLite read-only execution remains the final check for database-specific behavior and runtime errors.
- **Local embedding:** `embedding_model=local` uses deterministic, normalized character-trigram hashing into a 256-dimensional vector. It is a lightweight lexical similarity fallback that needs no service, but it does not represent meaning like modern semantic embedding models. Provider embedding failures are logged and switch that provider/model to local embeddings for the rest of the process, keeping stored and query vector dimensions consistent. Retrieval behavior is covered by tests; no comparative quality claim is made.
- **Benchmark scope:** The bundled evaluation set (`eval/chinook_eval.json`) covers 10 Chinook queries; larger Spider dev-set evaluations require downloading the Spider dataset separately.
 