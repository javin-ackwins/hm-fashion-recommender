import pytest

from recsys_hm.metrics import (
    average_precision_at_k,
    mean_average_precision_at_k,
    recall_at_k,
)


def test_perfect_prediction_scores_one():
    assert average_precision_at_k(["A", "B"], ["A", "B", "X"]) == 1.0


def test_no_hits_scores_zero():
    assert average_precision_at_k(["A", "B"], ["X", "Y", "Z"]) == 0.0


def test_worked_example():
    # Bought A, B, C. We recommend A (hit), X, B (hit), Y.
    # Precision at the hits: 1/1 and 2/3. Divide by 3 items bought.
    expected = (1 / 1 + 2 / 3) / 3
    assert average_precision_at_k(["A", "B", "C"], ["A", "X", "B", "Y"]) == pytest.approx(expected)


def test_order_matters():
    early = average_precision_at_k(["A"], ["A", "X", "Y"])
    late = average_precision_at_k(["A"], ["X", "Y", "A"])
    assert early > late


def test_repeated_recommendation_counts_once():
    assert average_precision_at_k(["A", "B"], ["A", "A", "A"]) == pytest.approx(0.5)


def test_only_first_k_count():
    assert average_precision_at_k(["A"], ["X", "Y", "A"], k=2) == 0.0


def test_more_than_k_purchases_is_capped():
    actual = [f"item{i}" for i in range(20)]
    predicted = actual[:12]
    assert average_precision_at_k(actual, predicted, k=12) == 1.0


def test_map_averages_customers_and_missing_customer_scores_zero():
    actual = {1: ["A"], 2: ["B"]}
    predicted = {1: ["A"]}  # nothing for customer 2
    assert mean_average_precision_at_k(actual, predicted) == pytest.approx(0.5)


def test_recall_ignores_order():
    actual = {1: ["A", "B"]}
    assert recall_at_k(actual, {1: ["X", "A", "B"]}) == 1.0
    assert recall_at_k(actual, {1: ["A", "X", "Y"]}) == pytest.approx(0.5)