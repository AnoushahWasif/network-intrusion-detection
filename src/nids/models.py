"""Day 4: binary detectors (attack = 1, normal = 0).

Every model is a scikit-learn estimator whose predict_proba(X)[:, 1] is the attack score, so
evaluate.py treats them all the same. Features go through the day 3 preprocessor, fitted inside
the pipeline on the fitting rows only.
"""

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from nids.data import LABEL, ROOT, load
from nids.evaluate import binary_metrics, bootstrap_interval, threshold_at_fpr
from nids.features import Splits, check_no_leakage, columns, preprocessor, split_validation

REPORT = ROOT / "reports" / "binary_validation.json"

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


def random_forest(with_ttl: bool = True) -> Pipeline:
    forest = RandomForestClassifier(
        n_estimators=200,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=0,
    )
    return Pipeline([("features", preprocessor(with_ttl)), ("model", forest)])


def lightgbm(with_ttl: bool = True, class_weight: str | None = None) -> Pipeline:
    boosting = LGBMClassifier(
        n_estimators=400,
        class_weight=class_weight,
        learning_rate=0.05,
        num_leaves=63,
        n_jobs=-1,
        random_state=0,
        verbose=-1,
    )
    return Pipeline([("features", preprocessor(with_ttl)), ("model", boosting)])


def all_models(with_ttl: bool = True) -> dict:
    return {
        **baselines(with_ttl),
        "random_forest": random_forest(with_ttl),
        "lightgbm": lightgbm(with_ttl),
    }


def attack_scores(model, X: pd.DataFrame) -> np.ndarray:
    return model.predict_proba(X)[:, 1]


def compare(splits: Splits, models_for=all_models, seed: int = 0) -> list[dict]:
    """Fit each model on the fitting rows; pick its 1%-FPR threshold on validation and report
    validation metrics at it. Recall is slightly optimistic because the threshold was chosen on
    the same rows; the test file, scored once at the end, gives the honest number."""
    rows = []
    for with_ttl in (True, False):
        check_no_leakage(splits, with_ttl)
        fit, valid = splits.fit[columns(with_ttl)], splits.valid[columns(with_ttl)]
        for name, model in models_for(with_ttl).items():
            model.fit(fit, splits.fit[LABEL])
            scores = attack_scores(model, valid)
            threshold = threshold_at_fpr(splits.valid[LABEL], scores)
            metrics = binary_metrics(splits.valid[LABEL], scores, threshold)
            low, high = bootstrap_interval(splits.valid[LABEL], scores, threshold, seed=seed)
            rows.append(
                {
                    "model": name,
                    "with_ttl": with_ttl,
                    "threshold": threshold,
                    **metrics,
                    "recall_low": low,
                    "recall_high": high,
                }
            )
    return rows


def _finite_or_none(value):
    return value if not isinstance(value, float) or math.isfinite(value) else None


def table(rows: list[dict]) -> str:
    lines = [f"{'model':<20} {'ttl':<4} {'recall@1%':>9} {'95% interval':>15} {'pr_auc':>7}"]
    for r in rows:
        interval = f"{r['recall_low']:.3f}-{r['recall_high']:.3f}"
        lines.append(
            f"{r['model']:<20} {'yes' if r['with_ttl'] else 'no':<4} {r['recall']:>9.3f} "
            f"{interval:>15} {r['pr_auc']:>7.3f}"
        )
    return "\n".join(lines)


def run(train: pd.DataFrame, out: Path = REPORT) -> list[dict]:
    rows = compare(split_validation(train))
    out.parent.mkdir(parents=True, exist_ok=True)
    clean = [{k: _finite_or_none(v) for k, v in r.items()} for r in rows]
    out.write_text(json.dumps(clean, indent=2, allow_nan=False) + "\n")
    return rows


def main(argv: list[str]) -> None:
    if argv:
        sys.exit("usage: python -m nids.models  (fits on the pinned training file)")
    print(table(run(load("train"))))
    print(f"\nwritten to {REPORT.relative_to(ROOT)}")


if __name__ == "__main__":
    main(sys.argv[1:])
