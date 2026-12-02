# Project status and remaining work

## Implemented and measured

- [x] Core SQLite text-to-SQL agent, provider configuration, retry loop, and JSONL logging.
- [x] Schema pruning with foreign-key bridge expansion and few-shot retrieval.
- [x] SQLGlot AST safety checks plus scope-aware table/column validation.
- [x] Read-only SQLite execution with query timeout and replacement decoding for invalid UTF-8 text.
- [x] Streamlit demo (`app.py`).
- [x] Demo GIF captured from the running Streamlit UI (`docs/demo.gif`) and embedded in README.
- [x] Chinook evaluation pipeline and recorded 10-question results (`eval/results.json`, `eval/results.csv`).
- [x] Spider-format evaluation runner with per-question database selection, separate train-split few-shot loading, and query-shape failure summaries.
- [x] Spider v1.0 dev benchmark completed for C1–C4 (1,034 questions); results and environment are documented in README and saved under `eval/spider/results/`.
- [x] Execution recovery and correct-answer recovery reported as separate metrics.
- [x] Pinned Python dependencies in `requirements.txt`.
- [x] Automated test suite after implementation changes (`47 passed`).

## Remaining research work

- [ ] Improve C3/C4 results; in this run few-shot retrieval did not outperform C2.
- [ ] Investigate the join and nested-query failure groups using individual per-question traces.
- [ ] Meet the PRD target of at least a 15-point improvement over C1; the measured best configuration was C2 at 74.2% versus C1 at 73.0%. Any target revision needs a documented rationale and agreement on the new criterion.
- [ ] Repeat the benchmark with another provider/model before making broader quality claims.

Spider archives and database files are downloaded locally but are not committed. Chinook and Spider results remain reported separately.

Milestone 4 deliverables (Streamlit UI, README, failure analysis, and demo GIF) are complete. The project-wide +15 percentage-point quality target remains unmet, so overall PRD success is still pending.
