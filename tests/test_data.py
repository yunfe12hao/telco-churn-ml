"""Tests for :mod:`telco_churn.data`."""

import numpy as np
import pandas as pd
import pytest

from telco_churn.config import CATEGORICAL_FEATURES, NUMERIC_FEATURES
from telco_churn.data import prepare_churn_data


def test_blank_total_charges_filled_only_for_zero_tenure(raw_csv, raw_frame):
    frame = raw_frame.copy()
    frame["TotalCharges"] = frame["TotalCharges"].astype(object)
    zero_rows = frame.index[:6]
    frame.loc[zero_rows, "tenure"] = 0
    frame.loc[zero_rows, "TotalCharges"] = " "          # the raw file stores blanks as spaces
    frame.to_csv(raw_csv, index=False)

    df_clean, *_ = prepare_churn_data(raw_csv)

    assert df_clean["TotalCharges"].dtype == float
    assert df_clean["TotalCharges"].isna().sum() == 0
    assert df_clean.loc[zero_rows, "TotalCharges"].eq(0).all()
    # Every other row keeps its original value.
    untouched = frame.drop(index=zero_rows)
    assert np.allclose(
        df_clean.loc[untouched.index, "TotalCharges"].astype(float),
        untouched["TotalCharges"].astype(float),
    )


def test_missing_total_charges_with_non_zero_tenure_raises(raw_csv, raw_frame):
    frame = raw_frame.copy()
    frame["TotalCharges"] = frame["TotalCharges"].astype(object)
    frame.loc[frame.index[0], "tenure"] = 12
    frame.loc[frame.index[0], "TotalCharges"] = ""
    frame.to_csv(raw_csv, index=False)

    with pytest.raises(ValueError, match="tenure"):
        prepare_churn_data(raw_csv)


def test_ids_and_target_are_not_model_features(raw_csv):
    df_clean, X_train, X_test, y_train, y_test = prepare_churn_data(raw_csv)

    assert "customerID" not in X_train.columns
    assert "Churn" not in X_train.columns
    # Column order follows the CSV, the content must be exactly the 19 modelling features.
    assert set(X_train.columns) == set(NUMERIC_FEATURES + CATEGORICAL_FEATURES)
    assert len(X_train.columns) == 19
    assert y_train.name == "Churn"


def test_split_is_stratified_fixed_and_disjoint(raw_csv, raw_frame):
    _, X_train, X_test, y_train, y_test = prepare_churn_data(raw_csv)

    n_rows = len(raw_frame)
    assert len(X_train) + len(X_test) == n_rows
    assert abs(len(X_test) - round(0.2 * n_rows)) <= 1
    assert set(X_train.index).isdisjoint(set(X_test.index))
    assert set(X_train.index) | set(X_test.index) == set(range(n_rows))

    # Stratification keeps the positive rate close to the population value.
    population_rate = (raw_frame["Churn"] == "Yes").mean()
    assert abs((y_train == "Yes").mean() - population_rate) < 0.02
    assert abs((y_test == "Yes").mean() - population_rate) < 0.02

    # X and y stay index-aligned.
    pd.testing.assert_index_equal(X_train.index, y_train.index)
    pd.testing.assert_index_equal(X_test.index, y_test.index)


def test_split_is_reproducible_across_calls(raw_csv):
    _, X_train_first, *_ = prepare_churn_data(raw_csv)
    _, X_train_second, *_ = prepare_churn_data(raw_csv)
    pd.testing.assert_index_equal(X_train_first.index, X_train_second.index)
