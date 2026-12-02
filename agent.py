"""
FR-7 / architecture (section 9): orchestrates the full pipeline --

  question -> schema pruning -> few-shot retrieval -> generation ->
  validation -> execution -> (on error: re-prompt, retry <=3) -> result

This is the single entry point app.py (Streamlit UI), CLI, and evaluate.py
(benchmark harness) call, so eval numbers and UI behavior share one code path.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

from config import CONFIG, validate_config
from executor import ExecutionResult, execute_sql
from generator import generate_sql_detailed, regenerate_sql_with_error_detailed
from logger import RunLogger
from retriever import FewShotStore, format_examples_for_prompt, prune_schema_detailed
from schema import get_cached_schema
from validator import ValidationResult, validate_sql


@dataclass
class AttemptTrace:
    attempt_number: int
    generated_sql: str
    validation: ValidationResult
    execution: ExecutionResult | None  # None if validation failed (never executed)
    generation_ms: float = 0.0
    validation_ms: float = 0.0
    execution_ms: float = 0.0
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None


@dataclass
class AgentResult:
    question: str
    final_sql: str | None
    success: bool
    columns: list[str] = field(default_factory=list)
    rows: list[tuple] = field(default_factory=list)
    attempts: list[AttemptTrace] = field(default_factory=list)
    pruning_warnings: list[str] = field(default_factory=list)
    pruned_tables: list[str] = field(default_factory=list)
    pruning_reasons: list[str] = field(default_factory=list)
    run_id: str | None = None
    total_ms: float = 0.0
    error: str | None = None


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
        validate_config(CONFIG, require_credentials=True)
        pipeline_start = time.monotonic()
        run_id = self.logger.new_run_id()

        t0 = time.monotonic()
        full_schema = get_cached_schema(self.db_path)
        schema_ms = round((time.monotonic() - t0) * 1000, 2)

        # --- FR-2: schema pruning ---
        t0 = time.monotonic()
        pruning_warnings: list[str] = []
        pruning_reasons: list[str] = []
        selected_by_llm: list[str] = []
        added_bridge_tables: list[str] = []
        if self.use_pruning:
            prune_res = prune_schema_detailed(question, full_schema)
            working_schema = prune_res.schema
            pruning_warnings = prune_res.warnings
            pruning_reasons = prune_res.reasons
            selected_by_llm = prune_res.selected_by_llm
            added_bridge_tables = prune_res.added_bridge_tables
        else:
            working_schema = full_schema
            pruning_reasons = ["Schema pruning disabled; using full schema."]
        pruning_ms = round((time.monotonic() - t0) * 1000, 2)
        schema_prompt = working_schema.to_prompt_string()

        # --- FR-3: few-shot retrieval ---
        t0 = time.monotonic()
        few_shot_block = ""
        few_shot_count = 0
        if self.use_few_shot and self.few_shot_store is not None:
            examples = self.few_shot_store.top_k(question)
            few_shot_count = len(examples)
            few_shot_block = format_examples_for_prompt(examples)
        fewshot_ms = round((time.monotonic() - t0) * 1000, 2)

        self.logger.log(
            run_id,
            "setup",
            question=question,
            provider=CONFIG.llm_provider,
            generation_model=CONFIG.generation_model,
            embedding_model=CONFIG.embedding_model,
            use_pruning=self.use_pruning,
            use_few_shot=self.use_few_shot,
            few_shot_count=few_shot_count,
            selected_by_llm=selected_by_llm,
            added_bridge_tables=added_bridge_tables,
            pruned_tables=working_schema.table_names(),
            pruning_reasons=pruning_reasons,
            pruning_warnings=pruning_warnings,
            schema_ms=schema_ms,
            pruning_ms=pruning_ms,
            fewshot_ms=fewshot_ms,
        )

        attempts: list[AttemptTrace] = []
        previous_sql: str | None = None
        previous_error: str | None = None

        # attempt 0 = first generation, attempts 1..max_retries = FR-7 self-correction
        for attempt_num in range(self.max_retries + 1):
            t_gen = time.monotonic()
            if attempt_num == 0:
                sql, llm_resp = generate_sql_detailed(question, schema_prompt, few_shot_block)
            else:
                sql, llm_resp = regenerate_sql_with_error_detailed(
                    question, schema_prompt, previous_sql or "", previous_error or "", few_shot_block
                )
            gen_ms = round((time.monotonic() - t_gen) * 1000, 2)

            self.logger.log(
                run_id,
                "generation",
                attempt=attempt_num,
                sql=sql,
                provider=llm_resp.provider,
                model=llm_resp.model,
                generation_ms=gen_ms,
                prompt_tokens=llm_resp.prompt_tokens,
                completion_tokens=llm_resp.completion_tokens,
                total_tokens=llm_resp.total_tokens,
            )

            t_val = time.monotonic()
            validation = validate_sql(sql, working_schema, row_limit=CONFIG.row_limit)
            val_ms = round((time.monotonic() - t_val) * 1000, 2)
            self.logger.log(
                run_id,
                "validation",
                attempt=attempt_num,
                is_valid=validation.is_valid,
                errors=validation.errors,
                warnings=validation.warnings,
                validation_ms=val_ms,
            )

            if not validation.is_valid:
                attempts.append(
                    AttemptTrace(
                        attempt_number=attempt_num,
                        generated_sql=sql,
                        validation=validation,
                        execution=None,
                        generation_ms=gen_ms,
                        validation_ms=val_ms,
                        prompt_tokens=llm_resp.prompt_tokens,
                        completion_tokens=llm_resp.completion_tokens,
                        total_tokens=llm_resp.total_tokens,
                    )
                )
                previous_sql, previous_error = sql, "; ".join(validation.errors)
                continue

            t_exec = time.monotonic()
            execution = execute_sql(validation.sql, self.db_path, CONFIG.query_timeout_seconds)
            exec_ms = round((time.monotonic() - t_exec) * 1000, 2)
            self.logger.log(
                run_id,
                "execution",
                attempt=attempt_num,
                success=execution.success,
                error=execution.error,
                row_count=len(execution.rows),
                elapsed_seconds=execution.elapsed_seconds,
                execution_ms=exec_ms,
            )
            attempts.append(
                AttemptTrace(
                    attempt_number=attempt_num,
                    generated_sql=sql,
                    validation=validation,
                    execution=execution,
                    generation_ms=gen_ms,
                    validation_ms=val_ms,
                    execution_ms=exec_ms,
                    prompt_tokens=llm_resp.prompt_tokens,
                    completion_tokens=llm_resp.completion_tokens,
                    total_tokens=llm_resp.total_tokens,
                )
            )

            if execution.success:
                total_ms = round((time.monotonic() - pipeline_start) * 1000, 2)
                result = AgentResult(
                    question=question,
                    final_sql=validation.sql,
                    success=True,
                    columns=execution.columns,
                    rows=execution.rows,
                    attempts=attempts,
                    pruning_warnings=pruning_warnings,
                    pruned_tables=working_schema.table_names(),
                    pruning_reasons=pruning_reasons,
                    run_id=run_id,
                    total_ms=total_ms,
                )
                self.logger.log(
                    run_id,
                    "final",
                    success=True,
                    sql=validation.sql,
                    retries_used=attempt_num,
                    total_ms=total_ms,
                )
                return result

            previous_sql, previous_error = sql, execution.error

        total_ms = round((time.monotonic() - pipeline_start) * 1000, 2)
        result = AgentResult(
            question=question,
            final_sql=previous_sql,
            success=False,
            attempts=attempts,
            pruning_warnings=pruning_warnings,
            pruned_tables=working_schema.table_names(),
            pruning_reasons=pruning_reasons,
            run_id=run_id,
            total_ms=total_ms,
            error=previous_error,
        )
        self.logger.log(
            run_id,
            "final",
            success=False,
            sql=previous_sql,
            error=previous_error,
            retries_used=max(0, len(attempts) - 1),
            total_ms=total_ms,
        )
        return result


if __name__ == "__main__":
    import sys

    from config import ConfigValidationError

    q = sys.argv[1] if len(sys.argv) > 1 else "How many artists are there?"
    try:
        validate_config(CONFIG, require_credentials=True)
        agent = TextToSQLAgent()
        result = agent.answer(q)
    except ConfigValidationError as e:
        print(f"Configuration error: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"Run failed: {e}")
        sys.exit(1)

    print(f"Question: {result.question}")
    print(f"Success: {result.success}")
    print(f"Final SQL: {result.final_sql}")
    print(f"Attempts: {len(result.attempts)} ({result.total_ms} ms)")
    if result.success:
        print(f"Columns: {result.columns}")
        print(f"Rows ({len(result.rows)}): {result.rows[:5]}")
    elif result.error:
        print(f"Error: {result.error}")
