"""
FR-7 / architecture (section 9): orchestrates the full pipeline --

  question -> schema pruning -> few-shot retrieval -> generation ->
  validation -> execution -> (on error: re-prompt, retry <=3) -> result

This is the single entry point both app.py (Streamlit UI) and evaluate.py
(benchmark harness) call, so the eval numbers and the UI's behavior can never
drift apart -- they run the literal same code path.

The four eval configurations from section 11 (C1-C4) are implemented as
feature flags on TextToSQLAgent rather than four separate code paths, which
is what makes the ablation trustworthy: C1 isn't a simplified reimplementation
that happens to produce similar numbers, it's this exact pipeline with
use_pruning=False, use_few_shot=False, max_retries=0.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from config import CONFIG
from executor import ExecutionResult, execute_sql
from generator import generate_sql, regenerate_sql_with_error
from logger import RunLogger
from retriever import FewShotStore, format_examples_for_prompt, prune_schema
from schema import DatabaseSchema, get_cached_schema
from validator import ValidationResult, validate_sql


@dataclass
class AttemptTrace:
    attempt_number: int
    generated_sql: str
    validation: ValidationResult
    execution: ExecutionResult | None  # None if validation failed (never executed)


@dataclass
class AgentResult:
    question: str
    final_sql: str | None
    success: bool
    columns: list[str] = field(default_factory=list)
    rows: list[tuple] = field(default_factory=list)
    attempts: list[AttemptTrace] = field(default_factory=list)
    pruning_warnings: list[str] = field(default_factory=list)
    run_id: str | None = None


class TextToSQLAgent:
    def __init__(
        self,
        db_path: str | None = None,
        few_shot_store: FewShotStore | None = None,
        use_pruning: bool = True,
        use_few_shot: bool = True,
        max_retries: int | None = None,
        logger: RunLogger | None = None,
    ):
        self.db_path = db_path or CONFIG.db_path
        self.use_pruning = use_pruning
        self.use_few_shot = use_few_shot
        self.max_retries = CONFIG.max_retries if max_retries is None else max_retries
        self.few_shot_store = few_shot_store
        self.logger = logger or RunLogger(CONFIG.log_path)

        if self.use_few_shot and self.few_shot_store is None:
            self.few_shot_store = FewShotStore.from_json(CONFIG.fewshot_store_path)

    def answer(self, question: str) -> AgentResult:
        run_id = self.logger.new_run_id()
        full_schema = get_cached_schema(self.db_path)

        # --- FR-2: schema pruning ---
        pruning_warnings: list[str] = []
        if self.use_pruning:
            working_schema, pruning_warnings = prune_schema(question, full_schema)
        else:
            working_schema = full_schema
        schema_prompt = working_schema.to_prompt_string()

        # --- FR-3: few-shot retrieval ---
        few_shot_block = ""
        if self.use_few_shot and self.few_shot_store is not None:
            examples = self.few_shot_store.top_k(question)
            few_shot_block = format_examples_for_prompt(examples)

        self.logger.log(
            run_id, "setup",
            question=question,
            use_pruning=self.use_pruning,
            use_few_shot=self.use_few_shot,
            pruned_tables=working_schema.table_names(),
            pruning_warnings=pruning_warnings,
        )

        attempts: list[AttemptTrace] = []
        previous_sql: str | None = None
        previous_error: str | None = None

        # attempt 0 = first generation, attempts 1..max_retries = FR-7 self-correction
        for attempt_num in range(self.max_retries + 1):
            if attempt_num == 0:
                sql = generate_sql(question, schema_prompt, few_shot_block)
            else:
                sql = regenerate_sql_with_error(
                    question, schema_prompt, previous_sql, previous_error, few_shot_block
                )
            self.logger.log(run_id, "generation", attempt=attempt_num, sql=sql)

            validation = validate_sql(sql, working_schema, row_limit=CONFIG.row_limit)
            self.logger.log(
                run_id, "validation", attempt=attempt_num,
                is_valid=validation.is_valid, errors=validation.errors, warnings=validation.warnings,
            )

            if not validation.is_valid:
                attempts.append(AttemptTrace(attempt_num, sql, validation, execution=None))
                previous_sql, previous_error = sql, "; ".join(validation.errors)
                continue

            execution = execute_sql(validation.sql, self.db_path, CONFIG.query_timeout_seconds)
            self.logger.log(
                run_id, "execution", attempt=attempt_num,
                success=execution.success, error=execution.error,
                row_count=len(execution.rows), elapsed_seconds=execution.elapsed_seconds,
            )
            attempts.append(AttemptTrace(attempt_num, sql, validation, execution))

            if execution.success:
                result = AgentResult(
                    question=question, final_sql=validation.sql, success=True,
                    columns=execution.columns, rows=execution.rows,
                    attempts=attempts, pruning_warnings=pruning_warnings, run_id=run_id,
                )
                self.logger.log(run_id, "final", success=True, sql=validation.sql)
                return result

            previous_sql, previous_error = sql, execution.error

        # Exhausted retries without a successful execution.
        result = AgentResult(
            question=question, final_sql=previous_sql, success=False,
            attempts=attempts, pruning_warnings=pruning_warnings, run_id=run_id,
        )
        self.logger.log(run_id, "final", success=False, sql=previous_sql, error=previous_error)
        return result


if __name__ == "__main__":
    import sys

    from llm_client import LLMNotConfiguredError

    q = sys.argv[1] if len(sys.argv) > 1 else "How many artists are there?"
    agent = TextToSQLAgent()
    try:
        result = agent.answer(q)
    except LLMNotConfiguredError as e:
        print(f"Setup needed: {e}")
        sys.exit(1)
    print(f"Question: {result.question}")
    print(f"Success: {result.success}")
    print(f"Final SQL: {result.final_sql}")
    print(f"Attempts: {len(result.attempts)}")
    if result.success:
        print(f"Columns: {result.columns}")
        print(f"Rows ({len(result.rows)}): {result.rows[:5]}")
