# Project status and remaining work

## Implemented

- [x] Core SQLite text-to-SQL agent, provider configuration, retry loop, and JSONL logging.
- [x] Schema pruning with foreign-key bridge expansion and few-shot retrieval.
- [x] SQLGlot AST safety checks plus scope-aware table/column validation.
- [x] Read-only SQLite execution with query timeout.
- [x] Streamlit demo (`app.py`).
- [x] Chinook evaluation pipeline and recorded 10-question results (`eval/results.json`, `eval/results.csv`).
- [x] Spider-format evaluation runner with per-question database selection, separate train-split few-shot loading, and query-structure failure summaries.
- [x] Execution recovery and correct-answer recovery reported as separate metrics.
- [x] Pinned Python dependencies in `requirements.txt`.

## Remaining before claiming Spider benchmark results

- [ ] Download Spider's dev split and database archive separately.
- [ ] Run C1, C2, C3, and C4 against Spider dev using `train_spider.json` only for few-shot examples.
- [ ] Review the generated category summaries and add an interpretation of the main failure modes to README.
- [ ] Record model/provider, exact dataset version and sample count, machine/runtime environment, and resulting metrics in README.
- [x] Run the complete automated test suite after implementation changes (`45 passed`).

The repo does not include Spider data or claim Spider scores. Chinook results are reported separately and cover 10 held-out questions.
