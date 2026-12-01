"""汇总交叉验证结果并计算二分类指标。"""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import cross_val_score, cross_validate

from .config import POSITIVE_LABEL


def evaluate_model_cv(estimator, X, y, cv, scoring="roc_auc"):
    """返回各折的验证得分、平均值和总体标准差。"""
    scores = cross_val_score(
        estimator=estimator,
        X=X,
        y=y,
        cv=cv,
        scoring=scoring,
        n_jobs=-1,
    )
    return {
        "fold_scores": scores,
        "mean_score": scores.mean(),
        "std_score": scores.std(),
    }


def diagnose_generalization(estimator, X, y, cv, scoring="roc_auc"):
    """比较同一组交叉验证折的训练和验证得分，并计算两者的平均得分差距。"""
    cv_results = cross_validate(
        estimator=estimator,
        X=X,
        y=y,
        cv=cv,
        scoring=scoring,
        return_train_score=True,    # 不仅返回验证集得分，也返回训练集得分情况
        n_jobs=-1,
    )
    train_scores = cv_results["train_score"]
    validation_scores = cv_results["test_score"]
    mean_train_score = train_scores.mean()
    mean_validation_score = validation_scores.mean()

    return {
        "train_scores": train_scores,
        "validation_scores": validation_scores,
        "mean_train_score": mean_train_score,
        "mean_validation_score": mean_validation_score,
        "generalization_gap": mean_train_score - mean_validation_score,
    }


def calculate_classification_metrics(y_true, y_pred, positive_label=POSITIVE_LABEL):
    """根据真实标签和预测标签计算分类指标。"""
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, pos_label=positive_label),
        "Recall": recall_score(y_true, y_pred, pos_label=positive_label),
        "F1-score": f1_score(y_true, y_pred, pos_label=positive_label),
    }


def evaluate_classifier(estimator, X_test, y_test, positive_label=POSITIVE_LABEL):
    """评估已拟合的分类器，返回分类指标和混淆矩阵。"""
    y_pred = estimator.predict(X_test)
    positive_index = np.where(estimator.classes_ == positive_label)[0][0]
    y_proba = estimator.predict_proba(X_test)[:, positive_index]
    y_true_binary = (np.asarray(y_test) == positive_label).astype(int)

    metrics = {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, pos_label=positive_label),
        "Recall": recall_score(y_test, y_pred, pos_label=positive_label),
        "F1": f1_score(y_test, y_pred, pos_label=positive_label),
        "ROC-AUC": roc_auc_score(y_true_binary, y_proba),
        "Average Precision": average_precision_score(y_true_binary, y_proba),
    }
    cm = confusion_matrix(y_test, y_pred, labels=estimator.classes_)
    return metrics, cm
