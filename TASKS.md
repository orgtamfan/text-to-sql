# Remaining work (per PRD milestones)

## Week 1–2 — DONE
- [x] Project structure, config, requirements
- [x] Chinook sample DB (`data/chinook.sqlite`)
- [x] `schema.py` — schema extraction (FR-1), verified against Chinook
- [x] `retriever.py` — schema pruning (FR-2) + few-shot retrieval (FR-3)
- [x] `generator.py` — SQL generation + self-correction re-prompt (FR-4)
- [x] `validator.py` — sqlglot SELECT-only / LIMIT / existence checks (FR-5),
      verified against 7 safety/correctness test cases
- [x] `executor.py` — read-only execution + timeout (FR-6), verified that a
      raw DELETE fails at the DB level independent of the validator
- [x] `agent.py` — full orchestration + retry loop (FR-7), with C1–C4 as
      constructor flags rather than separate code paths
- [x] `logger.py` — JSONL observability logging, verified round-trip

**Not yet verified end-to-end**: everything that calls the OpenAI API
(`generate_sql`, `regenerate_sql_with_error`, `prune_schema`,
`FewShotStore.top_k`) — this sandbox has no `OPENAI_API_KEY`. Structural
correctness (imports, prompt construction, fence-stripping) is verified;
actual LLM output quality is not. **First thing to check once you add a key:**
run `python3 agent.py "How many artists are there?"` and a couple of harder
multi-join Chinook questions, and read `logs/run_log.jsonl` to sanity-check
the full trace.

## Week 3 — TODO: Evaluation harness
- [ ] Download/prepare Spider dev set (question, gold SQL, per-question DB)
- [ ] Build a **separate** Spider train-split few-shot store (do not reuse
      `data/fewshot_examples.json`, which is Chinook-only)
- [ ] `evaluate.py`: run `TextToSQLAgent` over the dev set for each of
      C1 (`use_pruning=False, use_few_shot=False, max_retries=0`),
      C2 (`use_pruning=True, use_few_shot=False, max_retries=0`),
      C3 (`use_pruning=True, use_few_shot=True, max_retries=0`),
      C4 (`use_pruning=True, use_few_shot=True, max_retries=3`)
- [ ] Execution-accuracy scorer: run gold SQL + generated SQL against the
      same per-question DB, compare result sets (order-insensitive unless
      gold has `ORDER BY`)
- [ ] Failure-category breakdown (wrong joins, ambiguous columns, aggregation
      mistakes, schema-linking errors) — likely needs a small LLM-based or
      rule-based classifier over the failed (question, gold, generated) triples
- [ ] Results table → README

## Week 4 — TODO: UI + polish
- [ ] `app.py` — Streamlit: question input, collapsible generated SQL,
      results table, retry trace, error display
- [ ] Architecture diagram image
- [ ] Demo GIF
- [ ] Failure analysis write-up in README
- [ ] Final pass: pin dependency versions in `requirements.txt`, confirm
      `python3 evaluate.py` is the single reproducible eval command the PRD
      asks for
