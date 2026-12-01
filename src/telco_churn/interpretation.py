"""在原始输入特征层面解释模型。"""

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.inspection import permutation_importance

from .config import RANDOM_STATE


def cross_validated_permutation_importance(
    estimator,
    X,
    y,
    cv,
    scoring="roc_auc",
    n_repeats=10,
    random_state=RANDOM_STATE,
):
    """返回各折置换重要性的平均值和折间样本标准差。"""
    feature_names = X.columns.tolist()
    fold_importances = []

    for train_idx, valid_idx in cv.split(X, y):
        X_fold_train = X.iloc[train_idx]
        X_fold_valid = X.iloc[valid_idx]
        y_fold_train = y.iloc[train_idx]
        y_fold_valid = y.iloc[valid_idx]

        fold_model = clone(estimator)
        fold_model.fit(X_fold_train, y_fold_train)
        result = permutation_importance(
            estimator=fold_model,
            X=X_fold_valid,
            y=y_fold_valid,
            scoring=scoring,
            n_repeats=n_repeats,
            random_state=random_state,
            n_jobs=-1,
        )
        fold_importances.append(result.importances_mean)

    importance_matrix = np.vstack(fold_importances)
    importance_df = pd.DataFrame(
        {
            "Feature": feature_names,
            "Importance Mean": importance_matrix.mean(axis=0),
            "Importance Std": importance_matrix.std(axis=0, ddof=1),
        }
    )
    return importance_df.sort_values("Importance Mean", ascending=False).reset_index(drop=True)
