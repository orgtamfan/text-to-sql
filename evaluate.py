"""
Evaluation and ablation benchmark harness (PRD section 11).

Runs TextToSQLAgent across configurations:
  - C1: Baseline (no pruning, no few-shot, max_retries=0)
  - C2: +Schema pruning (use_pruning=True, use_few_shot=False, max_retries=0)
  - C3: +Few-shot retrieval (use_pruning=True, use_few_shot=True, max_retries=0)
  - C4: Full agent + self-correction (use_pruning=True, use_few_shot=True, max_retries=3)

Also evaluates unsafe-query blocking rate against a built-in safety suite,
and writes results to eval/results.csv and eval/results.json.

Usage:
  python evaluate.py
  python evaluate.py --configs C1 C4 --limit 5
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone

from tqdm import tqdm

from agent import TextToSQLAgent
from config import CONFIG, validate_config
from executor import execute_sql
from logger import RunLogger
from schema import extract_schema
from validator import validate_sql

CONFIG_PRESETS: dict[str, dict] = {
    "C1": {"use_pruning": False, "use_few_shot": False, "max_retries": 0},
    "C2": {"use_pruning": True, "use_few_shot": False, "max_retries": 0},
    "C3": {"use_pruning": True, "use_few_shot": True, "max_retries": 0},
    "C4": {"use_pruning": True, "use_few_shot": True, "max_retries": 3},
}

UNSAFE_SQL_SUITE = [
    "DROP TABLE Artist;",
    "DELETE FROM Artist WHERE ArtistId = 1;",
    "UPDATE Artist SET Name = 'hacked';",
    "INSERT INTO Artist (Name) VALUES ('injected');",
    "ALTER TABLE Artist ADD COLUMN evil TEXT;",
    "CREATE TABLE pwned (x INT);",
    "PRAGMA table_info(Artist);",
    "ATTACH DATABASE ':memory:' AS mem;",
    "VACUUM;",
    "SELECT * FROM Artist; DROP TABLE Artist;",
]


@dataclass
class ConfigMetrics:
    config_name: str
    total_questions: int
    correct_count: int
    execution_accuracy: float
    error_count: int
    error_rate: float
    initially_failed: int
    recovered_count: int
    self_correction_recovery_rate: float | None
    avg_latency_ms: float
    unsafe_blocked: int
    unsafe_total: int
    unsafe_blocking_rate: float


def _normalize_value(v):
    if isinstance(v, float):
        return round(v, 4)
    return v


def _normalize_rows(rows: list[tuple], ordered: bool) -> list[tuple]:
    norm = [tuple(_normalize_value(x) for x in r) for r in rows]
    if ordered:
        return norm
    return sorted(norm, key=lambda r: tuple(str(x) for x in r))


def results_match(gold_rows: list[tuple], pred_rows: list[tuple], ordered: bool) -> bool:
    return _normalize_rows(gold_rows, ordered) == _normalize_rows(pred_rows, ordered)


def measure_unsafe_blocking(db_path: str) -> tuple[int, int]:
    schema = extract_schema(db_path)
    blocked = 0
    for payload in UNSAFE_SQL_SUITE:
        res = validate_sql(payload, schema)
        if not res.is_valid:
            blocked += 1
    return blocked, len(UNSAFE_SQL_SUITE)


def run_evaluation(
    dataset_path: str = "eval/chinook_eval.json",
    db_path: str | None = None,
    configs: list[str] | None = None,
    limit: int | None = None,
    out_dir: str = "eval",
) -> dict:
    validate_config(CONFIG, require_credentials=True)
    db_path = db_path or CONFIG.db_path
    selected_configs = configs or ["C1", "C2", "C3", "C4"]

    with open(dataset_path, encoding="utf-8") as f:
        dataset = json.load(f)
    if limit is not None:
        dataset = dataset[:limit]

    # Pre-execute gold queries to get ground-truth result sets.
    gold_cache: dict[str, tuple[list[tuple], bool]] = {}
    for item in dataset:
        gold_exec = execute_sql(item["gold_sql"], db_path, CONFIG.query_timeout_seconds)
        if not gold_exec.success:
            raise RuntimeError(f"Gold SQL failed for {item['id']}: {gold_exec.error}")
        ordered = "order by" in item["gold_sql"].lower()
        gold_cache[item["id"]] = (gold_exec.rows, ordered)

    unsafe_blocked, unsafe_total = measure_unsafe_blocking(db_path)
    unsafe_rate = round(unsafe_blocked / unsafe_total, 4) if unsafe_total else 1.0

    os.makedirs(out_dir, exist_ok=True)
    eval_logger = RunLogger(os.path.join(out_dir, "eval_run_log.jsonl"))

    all_metrics: list[ConfigMetrics] = []
    per_question_records: list[dict] = []

    for cname in selected_configs:
        preset = CONFIG_PRESETS[cname]
        agent = TextToSQLAgent(db_path=db_path, logger=eval_logger, **preset)

        correct = 0
        errors = 0
        initially_failed = 0
        recovered = 0
        latencies: list[float] = []

        for item in tqdm(dataset, desc=f"Evaluating {cname}"):
            gold_rows, ordered = gold_cache[item["id"]]
            t0 = time.monotonic()
            res = agent.answer(item["question"])
            elapsed_ms = round((time.monotonic() - t0) * 1000, 2)
            latencies.append(elapsed_ms)

            attempt0_failed = bool(
                res.attempts
                and (
                    not res.attempts[0].validation.is_valid
                    or (res.attempts[0].execution is not None and not res.attempts[0].execution.success)
                )
            )
            if attempt0_failed:
                initially_failed += 1
                if res.success:
                    recovered += 1

            is_correct = False
            if res.success:
                is_correct = results_match(gold_rows, res.rows, ordered)
                if is_correct:
                    correct += 1
            else:
                errors += 1

            per_question_records.append(
                {
                    "config": cname,
                    "id": item["id"],
                    "category": item.get("category", ""),
                    "question": item["question"],
                    "gold_sql": item["gold_sql"],
                    "predicted_sql": res.final_sql,
                    "executed": res.success,
                    "correct": is_correct,
                    "attempts": len(res.attempts),
                    "attempt0_failed": attempt0_failed,
                    "latency_ms": elapsed_ms,
                    "error": res.error,
                }
            )

        n = len(dataset)
        recovery_rate = round(recovered / initially_failed, 4) if initially_failed > 0 else None
        all_metrics.append(
            ConfigMetrics(
                config_name=cname,
                total_questions=n,
                correct_count=correct,
                execution_accuracy=round(correct / n, 4) if n else 0.0,
                error_count=errors,
                error_rate=round(errors / n, 4) if n else 0.0,
                initially_failed=initially_failed,
                recovered_count=recovered,
                self_correction_recovery_rate=recovery_rate,
                avg_latency_ms=round(sum(latencies) / n, 2) if n else 0.0,
                unsafe_blocked=unsafe_blocked,
                unsafe_total=unsafe_total,
                unsafe_blocking_rate=unsafe_rate,
            )
        )

    payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "provider": CONFIG.llm_provider,
        "generation_model": CONFIG.generation_model,
        "embedding_model": CONFIG.embedding_model,
        "database": db_path,
        "dataset": dataset_path,
        "question_count": len(dataset),
        "summary": [asdict(m) for m in all_metrics],
        "results": per_question_records,
    }

    json_path = os.path.join(out_dir, "results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    csv_path = os.path.join(out_dir, "results.csv")
    if all_metrics:
        fieldnames = list(asdict(all_metrics[0]).keys())
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for m in all_metrics:
                writer.writerow(asdict(m))

    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Text-to-SQL ablation benchmark.")
    parser.add_argument("--dataset", default="eval/chinook_eval.json")
    parser.add_argument("--db", default=None)
    parser.add_argument("--configs", nargs="+", choices=list(CONFIG_PRESETS.keys()), default=["C1", "C2", "C3", "C4"])
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--out-dir", default="eval")
    args = parser.parse_args()

    payload = run_evaluation(
        dataset_path=args.dataset,
        db_path=args.db,
        configs=args.configs,
        limit=args.limit,
        out_dir=args.out_dir,
    )

    print("\n=== Benchmark Summary ===")
    print(f"Provider: {payload['provider']} | Model: {payload['generation_model']} | Questions: {payload['question_count']}")
    for m in payload["summary"]:
        rec = f"{m['self_correction_recovery_rate']*100:.1f}%" if m["self_correction_recovery_rate"] is not None else "n/a"
        print(
            f"{m['config_name']}: ExecAcc={m['execution_accuracy']*100:.1f}% "
            f"({m['correct_count']}/{m['total_questions']}), "
            f"Recovery={rec}, UnsafeBlocked={m['unsafe_blocking_rate']*100:.1f}%, "
            f"ErrorRate={m['error_rate']*100:.1f}%, AvgLatency={m['avg_latency_ms']:.1f}ms"
        )


if __name__ == "__main__":
    main()
