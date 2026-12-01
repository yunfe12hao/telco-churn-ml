"""Tests for the preprocessing column transformer and the three pipelines."""

import numpy as np
import pandas as pd
import pytest

from telco_churn.config import CATEGORICAL_FEATURES, NUMERIC_FEATURES, POSITIVE_LABEL
from telco_churn.pipelines import (
    build_decision_tree_pipeline,
    build_logistic_pipeline,
    build_random_forest_pipeline,
)
from telco_churn.preprocessing import build_preprocessor


def transformed(preprocessor, X):
    matrix = preprocessor.fit_transform(X)
    names = preprocessor.get_feature_names_out()
    return pd.DataFrame(matrix, columns=names, index=X.index)


def test_logistic_scales_numeric_features(feature_frame):
    X, _ = feature_frame
    preprocessor = build_preprocessor(scale_numeric=True)
    frame = transformed(preprocessor, X)

    numeric_columns = [f"num__{column}" for column in NUMERIC_FEATURES]
    np.testing.assert_allclose(frame[numeric_columns].mean(), 0, atol=1e-10)
    np.testing.assert_allclose(frame[numeric_columns].std(ddof=0), 1, atol=1e-10)


def test_tree_preprocessor_passes_numeric_through(feature_frame):
    X, _ = feature_frame
    preprocessor = build_preprocessor(scale_numeric=False)
    frame = transformed(preprocessor, X)

    for column in NUMERIC_FEATURES:
        np.testing.assert_allclose(frame[f"num__{column}"].to_numpy(), X[column].to_numpy())
    # 3 numeric + one-hot columns of 16 categorical features.
    assert frame.shape[1] == 3 + sum(X[column].nunique() for column in CATEGORICAL_FEATURES)


def test_unknown_categories_are_ignored_at_transform(feature_frame):
    X, _ = feature_frame
    preprocessor = build_preprocessor()
    preprocessor.fit(X)

    unseen = X.iloc[[0]].copy()
    unseen["Contract"] = "Three year"      # not present during fit
    unseen["PaymentMethod"] = "Crypto"

    matrix = preprocessor.transform(unseen)
    assert matrix.shape[0] == 1
    assert np.isfinite(matrix).all()


@pytest.mark.parametrize(
    "builder",
    [build_logistic_pipeline, build_decision_tree_pipeline, build_random_forest_pipeline],
)
def test_pipeline_accepts_raw_frame_and_returns_probabilities(builder, feature_frame):
    X, y = feature_frame
    pipeline = builder()

    pipeline.fit(X, y)
    predictions = pipeline.predict(X)
    probabilities = pipeline.predict_proba(X)

    assert set(predictions).issubset(set(y.unique()))
    assert probabilities.shape == (len(X), len(pipeline.classes_))
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)

    positive_index = np.flatnonzero(pipeline.classes_ == POSITIVE_LABEL)[0]
    assert probabilities[:, positive_index].min() >= 0
    assert probabilities[:, positive_index].max() <= 1


def test_pipeline_survives_unseen_category_at_predict(feature_frame):
    X, y = feature_frame
    pipeline = build_logistic_pipeline()
    pipeline.fit(X, y)

    unseen = X.iloc[[0]].copy()
    unseen["InternetService"] = "Satellite"
    assert pipeline.predict_proba(unseen).shape == (1, 2)


def test_preprocessor_requires_all_declared_columns(feature_frame):
    X, _ = feature_frame
    with pytest.raises(ValueError):
        build_preprocessor().fit(X.drop(columns=["Contract"]))
