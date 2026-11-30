"""Model construction and optional feature selection."""

import numpy as np

from sklearn.base import BaseEstimator
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    AdaBoostClassifier,
    BaggingClassifier,
    RandomForestClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
)
from sklearn.feature_selection import SelectorMixin
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.random_projection import SparseRandomProjection
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.preprocessing import build_preprocessor


def oblique_random_forest(
    n_estimators: int = 100,
    n_components: int = 10,
    density="auto",
    random_state=None,
    n_jobs=None,
    **tree_params,
):
    """Build a forest of trees using random feature projections."""
    tree_params.setdefault("max_features", "sqrt")

    oblique_tree = Pipeline([
        (
            "project",
            SparseRandomProjection(
                n_components=n_components,
                density=density,
            ),
        ),
        ("tree", DecisionTreeClassifier(**tree_params)),
    ])

    return BaggingClassifier(
        estimator=oblique_tree,
        n_estimators=n_estimators,
        random_state=random_state,
        n_jobs=n_jobs,
    )


def adaboost(max_depth: int = 1, **params):
    """Build AdaBoost with decision trees of the chosen depth."""
    return AdaBoostClassifier(
        estimator=DecisionTreeClassifier(max_depth=max_depth),
        **params,
    )


_MODELS = {
    "dummy": DummyClassifier,
    "logistic_regression": LogisticRegression,
    "decision_tree": DecisionTreeClassifier,
    "random_forest": RandomForestClassifier,
    "oblique_random_forest": oblique_random_forest,
    "adaboost": adaboost,
    "gradient_boosting": GradientBoostingClassifier,
    "hist_gradient_boosting": HistGradientBoostingClassifier,
    "naive_bayes": GaussianNB,
    "xgboost": XGBClassifier,
}


def build_model(model_config: dict):
    model_type = model_config["type"]
    params = model_config.get("params") or {}

    if model_type not in _MODELS:
        raise ValueError(
            f"Unknown model type: {model_type}. "
            f"Options: {list(_MODELS)}"
        )

    return _MODELS[model_type](**params)


class VoteSelector(SelectorMixin, BaseEstimator):
    """Keep features selected by at least min_votes models."""

    def __init__(self, min_votes: int = 2, random_state=None):
        self.min_votes = min_votes
        self.random_state = random_state

    def fit(self, X, y):
        self.n_features_in_ = X.shape[1]

        forest = RandomForestClassifier(
            n_estimators=200,
            min_samples_leaf=20,
            random_state=self.random_state,
            n_jobs=-1,
        ).fit(X, y)

        booster = GradientBoostingClassifier(
            random_state=self.random_state,
        ).fit(X, y)

        lasso = LogisticRegression(
            l1_ratio=1.0,
            C=0.01,
            solver="liblinear",
        ).fit(X, y)

        forest_votes = (
            forest.feature_importances_
            > forest.feature_importances_.mean()
        ).astype(int)

        booster_votes = (
            booster.feature_importances_
            > booster.feature_importances_.mean()
        ).astype(int)

        lasso_votes = (
            np.abs(lasso.coef_[0]) > 1e-8
        ).astype(int)

        self.votes_ = forest_votes + booster_votes + lasso_votes
        self.support_ = self.votes_ >= self.min_votes

        return self

    def _get_support_mask(self):
        return self.support_


def build_pipeline(
    preprocessing_config: dict,
    model_config: dict,
    selection_config: dict = None,
    memory=None,
) -> Pipeline:
    steps = [
        ("prep", build_preprocessor(preprocessing_config)),
    ]

    if selection_config and selection_config.get("enabled", False):
        steps.append((
            "select",
            VoteSelector(
                min_votes=selection_config.get("min_votes", 2),
                random_state=selection_config.get("random_state"),
            ),
        ))

    steps.append(("model", build_model(model_config)))

    return Pipeline(steps, memory=memory)