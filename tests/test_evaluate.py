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
