"""为建模实验构建尚未拟合的分类流水线。"""

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from .config import RANDOM_STATE
from .preprocessing import build_preprocessor


def build_logistic_pipeline():
    """构建对数值特征进行标准化的逻辑回归流水线。"""
    return Pipeline(
        steps=[
            ("preprocess", build_preprocessor(scale_numeric=True)),
            ("model", LogisticRegression(max_iter=1000)),
        ]
    )


def build_decision_tree_pipeline(
    max_depth=None,
    min_samples_split=2,
    min_samples_leaf=1,
    ccp_alpha=0.0,
):
    """构建决策树流水线，可设置预剪枝和成本复杂度剪枝参数。"""
    return Pipeline(
        steps=[
            ("preprocess", build_preprocessor(scale_numeric=False)),
            (
                "model",
                DecisionTreeClassifier(
                    criterion="gini",
                    max_depth=max_depth,
                    min_samples_split=min_samples_split,
                    min_samples_leaf=min_samples_leaf,
                    ccp_alpha=ccp_alpha,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


def build_random_forest_pipeline(
    n_estimators=100,
    max_features="sqrt",
    max_depth=None,
    min_samples_split=2,
    min_samples_leaf=1,
):
    """构建使用有放回抽样的随机森林流水线。"""
    return Pipeline(
        steps=[
            ("preprocess", build_preprocessor(scale_numeric=False)),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=n_estimators,
                    max_features=max_features,
                    max_depth=max_depth,
                    min_samples_split=min_samples_split,
                    min_samples_leaf=min_samples_leaf,
                    bootstrap=True,     # 使用有放回抽样
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                ),
            ),
        ]
    )
