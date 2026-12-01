"""Shared synthetic fixtures for the test-suite.

The fixtures build small, fully deterministic frames with the same schema as
``data/Telco-Customer-Churn.csv`` so unit tests never touch the real data or run
a full grid search.
"""

import numpy as np
import pandas as pd
import pytest

from telco_churn.config import CATEGORICAL_FEATURES, NUMERIC_FEATURES

CATEGORY_VALUES = {
    "gender": ["Female", "Male"],
    "SeniorCitizen": [0, 1],
    "Partner": ["No", "Yes"],
    "Dependents": ["No", "Yes"],
    "PhoneService": ["No", "Yes"],
    "MultipleLines": ["No", "No phone service", "Yes"],
    "InternetService": ["DSL", "Fiber optic", "No"],
    "OnlineSecurity": ["No", "No internet service", "Yes"],
    "OnlineBackup": ["No", "No internet service", "Yes"],
    "DeviceProtection": ["No", "No internet service", "Yes"],
    "TechSupport": ["No", "No internet service", "Yes"],
    "StreamingTV": ["No", "No internet service", "Yes"],
    "StreamingMovies": ["No", "No internet service", "Yes"],
    "Contract": ["Month-to-month", "One year", "Two year"],
    "PaperlessBilling": ["No", "Yes"],
    "PaymentMethod": [
        "Bank transfer (automatic)",
        "Credit card (automatic)",
        "Electronic check",
        "Mailed check",
    ],
}


def build_raw_frame(n_rows: int = 300, positive_rate: float = 1 / 3, seed: int = 0) -> pd.DataFrame:
    """Return a deterministic raw-schema frame with n_rows records."""
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame(
        {
            "customerID": [f"{i:04d}-TEST{i % 10}" for i in range(n_rows)],
            "tenure": rng.integers(1, 72, size=n_rows),
            "MonthlyCharges": np.round(rng.uniform(20, 110, size=n_rows), 2),
            "TotalCharges": np.round(rng.uniform(100, 8000, size=n_rows), 2),
        }
    )
    for column in CATEGORICAL_FEATURES:
        values = CATEGORY_VALUES[column]
        frame[column] = rng.choice(values, size=n_rows)
    n_positive = int(round(n_rows * positive_rate))
    frame["Churn"] = ["Yes"] * n_positive + ["No"] * (n_rows - n_positive)
    return frame[
        ["customerID", "gender", "SeniorCitizen", "Partner", "Dependents", "tenure",
         "PhoneService", "MultipleLines", "InternetService", "OnlineSecurity",
         "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
         "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
         "MonthlyCharges", "TotalCharges", "Churn"]
    ]


def build_feature_frame(n_rows: int = 300, seed: int = 0):
    """Return (X, y) with the 19 modelling columns used by the pipelines."""
    raw = build_raw_frame(n_rows=n_rows, seed=seed)
    X = raw[NUMERIC_FEATURES + CATEGORICAL_FEATURES].copy()
    y = raw["Churn"].copy()
    return X, y


@pytest.fixture
def raw_frame():
    return build_raw_frame()


@pytest.fixture
def feature_frame():
    return build_feature_frame()


@pytest.fixture
def raw_csv(tmp_path, raw_frame):
    path = tmp_path / "Telco-Customer-Churn.csv"
    raw_frame.to_csv(path, index=False)
    return path
