"""Day 4: binary detectors (attack = 1, normal = 0).

Every model is a scikit-learn estimator whose predict_proba(X)[:, 1] is the attack score, so
evaluate.py treats them all the same. Features go through the day 3 preprocessor, fitted inside
the pipeline on the fitting rows only.
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from nids.features import preprocessor

MAX_TTL = 255


class TtlRule(ClassifierMixin, BaseEstimator):
    """The one-feature baseline (decision 4): the source TTL alone, nothing learned. In this
    testbed it nearly gives the label away, so every real model has to beat it to count."""

    def fit(self, X: pd.DataFrame, y=None):
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        score = np.clip(X["sttl"].to_numpy(dtype=float), 0, MAX_TTL) / MAX_TTL
        return np.column_stack([1 - score, score])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def logistic_regression(with_ttl: bool = True) -> Pipeline:
    return Pipeline(
        [
            ("features", preprocessor(with_ttl)),
            ("model", LogisticRegression(class_weight="balanced", max_iter=2000)),
        ]
    )


def baselines(with_ttl: bool = True) -> dict:
    models = {
        "majority": DummyClassifier(strategy="prior"),
        "logistic_regression": logistic_regression(with_ttl),
    }
    if with_ttl:
        models["ttl_rule"] = TtlRule()
    return models


def attack_scores(model, X: pd.DataFrame) -> np.ndarray:
    return model.predict_proba(X)[:, 1]
