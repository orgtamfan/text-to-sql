import json
from types import SimpleNamespace

import evaluate
from evaluate import measure_unsafe_blocking, results_match


def test_results_match_unordered_and_ordered():
    gold = [(1, "b"), (2, "a")]
    pred_reordered = [(2, "a"), (1, "b")]
    assert results_match(gold, pred_reordered, ordered=False)
    assert not results_match(gold, pred_reordered, ordered=True)


def test_measure_unsafe_blocking_blocks_all_payloads():
    blocked, total = measure_unsafe_blocking("data/chinook.sqlite")
    assert total > 0
    assert blocked == total


def test_recovery_rates_require_gold_match_for_correct_recovery(tmp_path, monkeypatch):
    dataset_path = tmp_path / "eval.json"
    dataset_path.write_text(json.dumps([
        {"id": "wrong", "question": "wrong result", "gold_sql": "SELECT COUNT(*) FROM Artist"},
        {"id": "right", "question": "right result", "gold_sql": "SELECT COUNT(*) FROM Artist"},
        {"id": "failed", "question": "failed", "gold_sql": "SELECT COUNT(*) FROM Artist"},
    ]), encoding="utf-8")

    class FakeAgent:
        def __init__(self, **kwargs):
            pass

        def answer(self, question):
            final_success = question != "failed"
            rows = [(0,)] if question == "wrong result" else [(275,)]
            return SimpleNamespace(
                attempts=[SimpleNamespace(
                    validation=SimpleNamespace(is_valid=False), execution=None
                )],
                success=final_success,
                rows=rows if final_success else [],
                final_sql="SELECT COUNT(*) FROM Artist" if final_success else None,
                error=None if final_success else "execution failed",
            )

    monkeypatch.setattr(evaluate, "TextToSQLAgent", FakeAgent)
    monkeypatch.setattr(evaluate, "validate_config", lambda *args, **kwargs: None)
    payload = evaluate.run_evaluation(
        dataset_path=str(dataset_path),
        db_path="data/chinook.sqlite",
        configs=["C1"],
        out_dir=str(tmp_path / "out"),
    )

    metrics = payload["summary"][0]
    assert metrics["initially_failed"] == 3
    assert metrics["execution_recovered_count"] == 2
    assert metrics["correct_recovered_count"] == 1
    assert metrics["execution_recovery_rate"] == 0.6667
    assert metrics["self_correction_recovery_rate"] == 0.3333


def test_spider_dataset_uses_per_question_database(tmp_path, monkeypatch):
    import shutil

    db_dir = tmp_path / "database" / "mini"
    db_dir.mkdir(parents=True)
    shutil.copy("data/chinook.sqlite", db_dir / "mini.sqlite")
    dataset_path = tmp_path / "dev.json"
    dataset_path.write_text(json.dumps([{
        "db_id": "mini",
        "question": "How many artists are there?",
        "query": "SELECT COUNT(*) FROM Artist",
    }]), encoding="utf-8")

    class FakeAgent:
        def __init__(self, db_path, **kwargs):
            assert db_path == str(db_dir / "mini.sqlite")

        def answer(self, question):
            return SimpleNamespace(
                attempts=[SimpleNamespace(
                    validation=SimpleNamespace(is_valid=True),
                    execution=SimpleNamespace(success=True),
                )],
                success=True,
                rows=[(275,)],
                final_sql="SELECT COUNT(*) FROM Artist",
                error=None,
            )

    monkeypatch.setattr(evaluate, "TextToSQLAgent", FakeAgent)
    monkeypatch.setattr(evaluate, "validate_config", lambda *args, **kwargs: None)
    payload = evaluate.run_evaluation(
        dataset_path=str(dataset_path),
        db_root=str(tmp_path / "database"),
        configs=["C1"],
        out_dir=str(tmp_path / "spider-results"),
    )

    assert payload["dataset"] == str(dataset_path)
    assert payload["results"][0]["db_id"] == "mini"
    assert payload["results"][0]["category"] == "aggregation"
    assert payload["results"][0]["correct"] is True
