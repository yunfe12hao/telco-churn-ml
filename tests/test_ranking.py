"""Tests for :mod:`telco_churn.ranking`."""

import numpy as np
import pandas as pd
import pytest

from telco_churn.ranking import build_risk_ranking


def _inputs():
    customer_ids = pd.Series(
        ["A", "B", "C", "D", "E"], index=[10, 11, 12, 13, 14], name="customerID"
    )
    y_true = pd.Series(["No", "Yes", "Yes", "No", "Yes"], index=[10, 11, 12, 13, 14])
    probabilities = np.array([0.2, 0.9, 0.9, 0.1, 0.5])
    return customer_ids, y_true, probabilities


def test_probability_descending_and_id_ascending_tie_break():
    customer_ids, y_true, probabilities = _inputs()
    risk = build_risk_ranking(customer_ids, y_true, probabilities)

    assert list(risk["customerID"]) == ["B", "C", "E", "A", "D"]
    assert risk["ChurnProbability"].is_monotonic_decreasing
    # B and C are tied at 0.9 and must be ordered by ascending customerID.
    tied = risk.loc[risk["ChurnProbability"] == 0.9, "customerID"].tolist()
    assert tied == sorted(tied)


def test_risk_rank_starts_at_one_and_is_contiguous():
    customer_ids, y_true, probabilities = _inputs()
    risk = build_risk_ranking(customer_ids, y_true, probabilities)

    assert risk["RiskRank"].tolist() == [1, 2, 3, 4, 5]
    assert risk["RiskRank"].dtype.kind == "i"
    assert risk.index.equals(pd.RangeIndex(5))


def test_labels_and_probabilities_stay_paired():
    customer_ids, y_true, probabilities = _inputs()
    risk = build_risk_ranking(customer_ids, y_true, probabilities)

    expected = dict(zip(customer_ids, y_true))
    for customer_id, probability, label in zip(
        risk["customerID"], risk["ChurnProbability"], risk["ActualChurn"]
    ):
        assert label == expected[customer_id]
        original_position = list(customer_ids).index(customer_id)
        assert probability == probabilities[original_position]


def test_index_mismatch_raises():
    customer_ids, y_true, probabilities = _inputs()
    y_true = y_true.copy()
    y_true.index = [10, 11, 12, 13, 99]

    with pytest.raises(ValueError, match="索引"):
        build_risk_ranking(customer_ids, y_true, probabilities)


def test_length_mismatch_raises():
    customer_ids, y_true, probabilities = _inputs()

    with pytest.raises(ValueError, match="长度"):
        build_risk_ranking(customer_ids, y_true, probabilities[:4])
