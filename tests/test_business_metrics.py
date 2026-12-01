"""Tests for :mod:`telco_churn.business_metrics` on a hand-checkable example."""

import numpy as np
import pandas as pd
import pytest

from telco_churn.business_metrics import calculate_ranking_metrics, calculate_top_k_metrics


def risk_frame(labels=("Yes", "No", "Yes", "Yes", "No")):
    return pd.DataFrame(
        {
            "customerID": [f"C{i}" for i in range(len(labels))],
            "ActualChurn": list(labels),
            "ChurnProbability": np.linspace(0.9, 0.1, len(labels)),
            "RiskRank": np.arange(1, len(labels) + 1),
        }
    )


def test_top_k_hand_calculated_example():
    risk = risk_frame()          # N = 5, P = 3
    metrics = calculate_top_k_metrics(risk, k=2)   # top 2 = Yes, No -> TP = 1

    assert metrics["K"] == 2
    assert metrics["True Positives"] == 1
    assert metrics["Contact Rate"] == pytest.approx(2 / 5)
    assert metrics["Baseline Rate"] == pytest.approx(3 / 5)
    assert metrics["Precision@K"] == pytest.approx(0.5)
    assert metrics["Recall@K"] == pytest.approx(1 / 3)
    assert metrics["Lift@K"] == pytest.approx(5 / 6)
    # Lift equals Precision / baseline rate, i.e. Recall / contact rate.
    assert metrics["Lift@K"] == pytest.approx(metrics["Precision@K"] / metrics["Baseline Rate"])


def test_k_equal_to_n_gives_full_recall_and_unit_lift():
    metrics = calculate_top_k_metrics(risk_frame(), k=5)

    assert metrics["True Positives"] == 3
    assert metrics["Recall@K"] == pytest.approx(1.0)
    assert metrics["Lift@K"] == pytest.approx(1.0)
    assert metrics["Precision@K"] == pytest.approx(0.6)


def test_ranking_table_matches_single_k_and_is_monotone():
    risk = risk_frame()
    ranking = calculate_ranking_metrics(risk)

    assert list(ranking.columns) == [
        "K", "Contact Rate", "True Positives", "Baseline Rate",
        "Precision@K", "Recall@K", "Lift@K",
    ]
    assert ranking["K"].tolist() == [1, 2, 3, 4, 5]
    assert ranking["Contact Rate"].iloc[-1] == pytest.approx(1.0)
    assert ranking["Recall@K"].is_monotonic_increasing
    assert ranking["True Positives"].is_monotonic_increasing

    for k in (1, 2, 5):
        single = calculate_top_k_metrics(risk, k=k)
        row = ranking.loc[ranking["K"] == k].iloc[0]
        for column in ("Contact Rate", "True Positives", "Precision@K", "Recall@K", "Lift@K"):
            assert row[column] == pytest.approx(single[column])

    # Lift is not required to be monotone, but must equal precision / baseline rate.
    baseline = ranking["Baseline Rate"].iloc[0]
    np.testing.assert_allclose(ranking["Lift@K"], ranking["Precision@K"] / baseline)


@pytest.mark.parametrize("k", [0, -1, 6])
def test_invalid_k_raises(k):
    with pytest.raises(ValueError):
        calculate_top_k_metrics(risk_frame(), k=k)


def test_empty_frame_raises():
    empty = risk_frame().iloc[0:0]
    with pytest.raises(ValueError):
        calculate_ranking_metrics(empty)


def test_no_positive_class_raises():
    no_churn = risk_frame(labels=("No", "No", "No", "No", "No"))
    with pytest.raises(ValueError, match="正类"):
        calculate_top_k_metrics(no_churn, k=2)
    with pytest.raises(ValueError, match="正类"):
        calculate_ranking_metrics(no_churn)


def test_precision_at_k_uses_current_k_as_denominator():
    ranking = calculate_ranking_metrics(risk_frame())
    np.testing.assert_allclose(
        ranking["Precision@K"],
        ranking["True Positives"] / ranking["K"],
    )
    np.testing.assert_allclose(ranking["Recall@K"], ranking["True Positives"] / 3)
