import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from telco_churn.config import CATEGORICAL_FEATURES, CLASS_LABELS, NUMERIC_FEATURES
from telco_churn.evaluation import (
    calculate_classification_metrics,
    diagnose_generalization,
    evaluate_classifier,
    evaluate_model_cv,
)
from telco_churn.interpretation import cross_validated_permutation_importance
from telco_churn.pipelines import (
    build_decision_tree_pipeline,
    build_logistic_pipeline,
    build_random_forest_pipeline,
)
from telco_churn.preprocessing import build_preprocessor


class ModelingSmokeTests(unittest.TestCase):
    def test_preprocessor_transformers(self):
        scaled = build_preprocessor()
        unscaled = build_preprocessor(scale_numeric=False)

        for preprocessor in (scaled, unscaled):
            numeric, categorical = preprocessor.transformers
            self.assertEqual((numeric[0], categorical[0]), ("num", "cat"))
            self.assertEqual(numeric[2], NUMERIC_FEATURES)
            self.assertEqual(categorical[2], CATEGORICAL_FEATURES)
            self.assertIsInstance(categorical[1], OneHotEncoder)
            self.assertEqual(categorical[1].handle_unknown, "ignore")

        self.assertIsInstance(scaled.transformers[0][1], StandardScaler)
        self.assertEqual(unscaled.transformers[0][1], "passthrough")
        self.assertEqual(len(NUMERIC_FEATURES) + len(CATEGORICAL_FEATURES), 19)
        self.assertEqual(CLASS_LABELS, ["No", "Yes"])

    def test_pipeline_parameters(self):
        configurations = [
            (build_logistic_pipeline(), {"max_iter": 1000}),
            (
                build_decision_tree_pipeline(),
                {
                    "criterion": "gini",
                    "max_depth": None,
                    "min_samples_split": 2,
                    "min_samples_leaf": 1,
                    "ccp_alpha": 0.0,
                    "random_state": 42,
                },
            ),
            (
                build_random_forest_pipeline(),
                {
                    "n_estimators": 100,
                    "max_features": "sqrt",
                    "max_depth": None,
                    "min_samples_split": 2,
                    "min_samples_leaf": 1,
                    "bootstrap": True,
                    "random_state": 42,
                    "n_jobs": -1,
                },
            ),
        ]

        for pipeline, expected in configurations:
            with self.subTest(model=type(pipeline.named_steps["model"]).__name__):
                self.assertEqual(list(pipeline.named_steps), ["preprocess", "model"])
                params = pipeline.get_params()
                self.assertEqual(
                    {name: params[f"model__{name}"] for name in expected}, expected
                )
                numeric_transformer = pipeline.named_steps["preprocess"].transformers[0][1]
                if "max_iter" in expected:
                    self.assertIsInstance(numeric_transformer, StandardScaler)
                else:
                    self.assertEqual(numeric_transformer, "passthrough")

    def test_cross_validation_interfaces(self):
        scores = np.array([0.8, 0.7, 0.75, 0.85, 0.9])
        train_scores = scores + 0.05
        estimator, X, y, cv = object(), object(), object(), object()

        with patch("telco_churn.evaluation.cross_val_score", return_value=scores) as score:
            result = evaluate_model_cv(estimator, X, y, cv)
        score.assert_called_once_with(
            estimator=estimator, X=X, y=y, cv=cv, scoring="roc_auc", n_jobs=-1
        )
        self.assertEqual(set(result), {"fold_scores", "mean_score", "std_score"})
        np.testing.assert_array_equal(result["fold_scores"], scores)
        self.assertAlmostEqual(result["mean_score"], scores.mean())
        self.assertAlmostEqual(result["std_score"], scores.std(ddof=0))

        with patch(
            "telco_churn.evaluation.cross_validate",
            return_value={"train_score": train_scores, "test_score": scores},
        ) as validate:
            diagnosis = diagnose_generalization(estimator, X, y, cv)
        validate.assert_called_once_with(
            estimator=estimator, X=X, y=y, cv=cv, scoring="roc_auc",
            return_train_score=True, n_jobs=-1,
        )
        self.assertEqual(
            set(diagnosis),
            {
                "train_scores", "validation_scores", "mean_train_score",
                "mean_validation_score", "generalization_gap",
            },
        )
        np.testing.assert_array_equal(diagnosis["train_scores"], train_scores)
        np.testing.assert_array_equal(diagnosis["validation_scores"], scores)
        self.assertAlmostEqual(diagnosis["mean_train_score"], train_scores.mean())
        self.assertAlmostEqual(diagnosis["mean_validation_score"], scores.mean())
        self.assertAlmostEqual(diagnosis["generalization_gap"], 0.05)

    def test_classification_uses_the_estimator_class_order(self):
        y_true = ["Yes", "No", "Yes", "No"]
        y_pred = ["Yes", "No", "Yes", "Yes"]
        estimator = Mock(classes_=np.array(["Yes", "No"]))
        estimator.predict.return_value = y_pred
        estimator.predict_proba.return_value = np.array(
            [[0.9, 0.1], [0.2, 0.8], [0.8, 0.2], [0.6, 0.4]]
        )

        label_metrics = calculate_classification_metrics(y_true, y_pred)
        self.assertEqual(set(label_metrics), {"Accuracy", "Precision", "Recall", "F1-score"})
        metrics, cm = evaluate_classifier(estimator, object(), y_true)
        self.assertEqual(
            set(metrics), {"Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "Average Precision"}
        )
        self.assertAlmostEqual(metrics["F1"], label_metrics["F1-score"])
        self.assertEqual(metrics["ROC-AUC"], 1.0)
        self.assertEqual(metrics["Average Precision"], 1.0)
        np.testing.assert_array_equal(cm, [[2, 0], [1, 1]])

    def test_permutation_importance_aggregates_five_validation_folds(self):
        columns = NUMERIC_FEATURES + CATEGORICAL_FEATURES
        X = pd.DataFrame(0, index=range(10), columns=columns)
        y = pd.Series(CLASS_LABELS * 5)
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        estimator = Mock()
        models = [Mock() for _ in range(5)]
        results = [
            Mock(importances_mean=np.arange(len(columns)) + fold)
            for fold in range(5)
        ]

        with (
            patch("telco_churn.interpretation.clone", side_effect=models) as clone,
            patch("telco_churn.interpretation.permutation_importance", side_effect=results) as permute,
        ):
            importance = cross_validated_permutation_importance(estimator, X, y, cv)

        self.assertEqual(clone.call_count, 5)
        self.assertTrue(all(call.args == (estimator,) for call in clone.call_args_list))
        self.assertEqual(permute.call_count, 5)
        for model, call, (train, valid) in zip(models, permute.call_args_list, cv.split(X, y)):
            train_X, train_y = model.fit.call_args.args
            pd.testing.assert_frame_equal(train_X, X.iloc[train])
            pd.testing.assert_series_equal(train_y, y.iloc[train])
            self.assertIs(call.kwargs["estimator"], model)
            pd.testing.assert_frame_equal(call.kwargs["X"], X.iloc[valid])
            pd.testing.assert_series_equal(call.kwargs["y"], y.iloc[valid])
            self.assertEqual(call.kwargs["scoring"], "roc_auc")
            self.assertEqual(call.kwargs["n_repeats"], 10)
            self.assertEqual(call.kwargs["random_state"], 42)
            self.assertEqual(call.kwargs["n_jobs"], -1)

        self.assertEqual(list(importance.columns), ["Feature", "Importance Mean", "Importance Std"])
        self.assertEqual(importance["Feature"].tolist(), columns[::-1])
        np.testing.assert_allclose(importance["Importance Mean"], np.arange(len(columns))[::-1] + 2)
        np.testing.assert_allclose(importance["Importance Std"], np.arange(5).std(ddof=1))


if __name__ == "__main__":
    unittest.main()
