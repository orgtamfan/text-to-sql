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
from pathlib import Path
from dataclasses import asdict, dataclass
from datetime import datetime, timezone

from tqdm import tqdm

from agent import TextToSQLAgent
from config import CONFIG, validate_config
from executor import execute_sql
from logger import RunLogger
from retriever import FewShotExample, FewShotStore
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
    execution_recovered_count: int
    correct_recovered_count: int
    execution_recovery_rate: float | None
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


def classify_query(sql: str) -> str:
    """Small reproducible Spider failure taxonomy based on gold SQL structure."""
    normalized = sql.lower()
    if "select" in normalized[normalized.find("select") + 6 :]:
        return "nested_query"
    if " join " in normalized:
        return "join"
    if any(token in normalized for token in ("group by", "count(", "sum(", "avg(", "max(", "min(")):
        return "aggregation"
    if " where " in normalized:
        return "filter"
    return "simple_select"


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
    db_root: str | None = None,
    fewshot_train_path: str | None = None,
) -> dict:
    validate_config(CONFIG, require_credentials=True)
    db_path = db_path or CONFIG.db_path
    selected_configs = configs or ["C1", "C2", "C3", "C4"]

    with open(dataset_path, encoding="utf-8") as f:
        dataset = json.load(f)
    is_spider = bool(dataset and "db_id" in dataset[0] and "query" in dataset[0])
    if is_spider and not db_root:
        raise ValueError("Spider data requires --db-root pointing to the Spider database directory.")
    if is_spider and any(name in selected_configs for name in ("C3", "C4")) and not fewshot_train_path:
        raise ValueError("Spider C3/C4 require --fewshot-train train_spider.json to prevent Chinook examples from being used.")
    fewshot_store = None
    if fewshot_train_path:
        if Path(fewshot_train_path).resolve() == Path(dataset_path).resolve():
            raise ValueError("Few-shot training data must be separate from the evaluation dataset.")
        if Path(fewshot_train_path).stem.lower() != "train_spider":
            raise ValueError("--fewshot-train must point to Spider's train_spider.json split.")
        with open(fewshot_train_path, encoding="utf-8") as f:
            train_rows = json.load(f)
        fewshot_store = FewShotStore([
            FewShotExample(question=row["question"], sql=row.get("query", row.get("sql", "")))
            for row in train_rows
            if row.get("question") and row.get("query", row.get("sql"))
        ])
    if limit is not None:
        dataset = dataset[:limit]

    # Pre-execute gold queries to get ground-truth result sets.
    gold_cache: dict[str, tuple[list[tuple], bool, str]] = {}
    normalized_dataset = []
    for index, item in enumerate(dataset):
        if is_spider:
            item = {
                **item,
                "id": str(item.get("id", index)),
                "gold_sql": item["query"],
            }
            item_db_path = os.path.join(db_root, item["db_id"], f"{item['db_id']}.sqlite")
            if not os.path.isfile(item_db_path):
                raise FileNotFoundError(f"Spider database not found for {item['db_id']}: {item_db_path}")
        else:
            item_db_path = db_path
        item["_db_path"] = item_db_path
        normalized_dataset.append(item)
        gold_exec = execute_sql(item["gold_sql"], item_db_path, CONFIG.query_timeout_seconds)
        if not gold_exec.success:
            raise RuntimeError(f"Gold SQL failed for {item['id']}: {gold_exec.error}")
        ordered = "order by" in item["gold_sql"].lower()
        gold_cache[item["id"]] = (gold_exec.rows, ordered, item_db_path)
    dataset = normalized_dataset

    safety_by_db = {
        path: measure_unsafe_blocking(path)
        for path in dict.fromkeys(item["_db_path"] for item in dataset)
    }
    unsafe_blocked = sum(counts[0] for counts in safety_by_db.values())
    unsafe_total = sum(counts[1] for counts in safety_by_db.values())
    unsafe_rate = round(unsafe_blocked / unsafe_total, 4) if unsafe_total else 1.0

    os.makedirs(out_dir, exist_ok=True)
    eval_logger = RunLogger(os.path.join(out_dir, "eval_run_log.jsonl"))

    all_metrics: list[ConfigMetrics] = []
    per_question_records: list[dict] = []

    for cname in selected_configs:
        preset = CONFIG_PRESETS[cname]
        correct = 0
        errors = 0
        initially_failed = 0
        execution_recovered = 0
        correct_recovered = 0
        latencies: list[float] = []

        for item in tqdm(dataset, desc=f"Evaluating {cname}"):
            gold_rows, ordered, item_db_path = gold_cache[item["id"]]
            agent = TextToSQLAgent(
                db_path=item_db_path,
                few_shot_store=fewshot_store,
                logger=eval_logger,
                **preset,
            )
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
            is_correct = False
            if res.success:
                is_correct = results_match(gold_rows, res.rows, ordered)
                if is_correct:
                    correct += 1
            else:
                errors += 1

            if attempt0_failed:
                initially_failed += 1
                if res.success:
                    execution_recovered += 1
                    if is_correct:
                        correct_recovered += 1

            per_question_records.append(
                {
                    "config": cname,
                    "id": item["id"],
                    "category": item.get("category") or classify_query(item["gold_sql"]),
                    "db_id": item.get("db_id"),
                    "question": item["question"],
                    "gold_sql": item["gold_sql"],
                    "predicted_sql": res.final_sql,
                    "executed": res.success,
                    "correct": is_correct,
                    "attempts": len(res.attempts),
                    "attempt0_failed": attempt0_failed,
                    "execution_recovered": attempt0_failed and res.success,
                    "correct_recovered": attempt0_failed and res.success and is_correct,
                    "latency_ms": elapsed_ms,
                    "error": res.error,
                }
            )

        n = len(dataset)
        execution_recovery_rate = (
            round(execution_recovered / initially_failed, 4) if initially_failed > 0 else None
        )
        recovery_rate = round(correct_recovered / initially_failed, 4) if initially_failed > 0 else None
        all_metrics.append(
            ConfigMetrics(
                config_name=cname,
                total_questions=n,
                correct_count=correct,
                execution_accuracy=round(correct / n, 4) if n else 0.0,
                error_count=errors,
                error_rate=round(errors / n, 4) if n else 0.0,
                initially_failed=initially_failed,
                execution_recovered_count=execution_recovered,
                correct_recovered_count=correct_recovered,
                execution_recovery_rate=execution_recovery_rate,
                self_correction_recovery_rate=recovery_rate,
                avg_latency_ms=round(sum(latencies) / n, 2) if n else 0.0,
                unsafe_blocked=unsafe_blocked,
                unsafe_total=unsafe_total,
                unsafe_blocking_rate=unsafe_rate,
            )
        )

    failure_analysis: dict[str, dict[str, int]] = {}
    for record in per_question_records:
        if not record["correct"]:
            category = record["category"] or "uncategorized"
            summary = failure_analysis.setdefault(category, {"failed": 0, "total": 0})
            summary["failed"] += 1
        category = record["category"] or "uncategorized"
        failure_analysis.setdefault(category, {"failed": 0, "total": 0})["total"] += 1

    payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "provider": CONFIG.llm_provider,
        "generation_model": CONFIG.generation_model,
        "embedding_model": CONFIG.embedding_model,
        "database": db_root if is_spider else db_path,
        "dataset": dataset_path,
        "question_count": len(dataset),
        "summary": [asdict(m) for m in all_metrics],
        "failure_analysis_by_category": failure_analysis,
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
    parser.add_argument("--db-root", default=None, help="Spider database directory containing <db_id>/<db_id>.sqlite")
    parser.add_argument("--fewshot-train", default=None, help="Optional Spider train_spider.json few-shot source")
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
        db_root=args.db_root,
        fewshot_train_path=args.fewshot_train,
    )

    print("\n=== Benchmark Summary ===")
    print(f"Provider: {payload['provider']} | Model: {payload['generation_model']} | Questions: {payload['question_count']}")
    for m in payload["summary"]:
        rec = f"{m['self_correction_recovery_rate']*100:.1f}%" if m["self_correction_recovery_rate"] is not None else "n/a"
        exec_rec = f"{m['execution_recovery_rate']*100:.1f}%" if m["execution_recovery_rate"] is not None else "n/a"
        print(
            f"{m['config_name']}: ExecAcc={m['execution_accuracy']*100:.1f}% "
            f"({m['correct_count']}/{m['total_questions']}), "
            f"CorrectRecovery={rec}, ExecutionRecovery={exec_rec}, "
            f"UnsafeBlocked={m['unsafe_blocking_rate']*100:.1f}%, "
            f"ErrorRate={m['error_rate']*100:.1f}%, AvgLatency={m['avg_latency_ms']:.1f}ms"
        )


if __name__ == "__main__":
    main()
