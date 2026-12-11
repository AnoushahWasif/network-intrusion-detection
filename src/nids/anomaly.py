"""Day 6: anomaly detectors that never see an attack label, against supervised LightGBM.

Each detector, preprocessor included, is fitted on the normal fitting rows only: a proto value
only attacks use is "infrequent" to it, as it would be for a detector deployed before any attack
was recorded. Scored exactly like day 4 (threshold at 1% FPR on validation), plus recall per
attack category at that threshold.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.ensemble import IsolationForest
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline

from nids.data import CATEGORY, LABEL, NORMAL, ROOT, load
from nids.evaluate import binary_metrics, bootstrap_interval, recall_by_category, threshold_at_fpr
from nids.features import Splits, check_no_leakage, columns, preprocessor, split_validation
from nids.models import attack_scores, lightgbm
from nids.report import write

REPORT = ROOT / "reports" / "anomaly_validation.json"


class Autoencoder(BaseEstimator):
    """An MLP trained to reproduce its input through a narrow middle layer. Flows unlike the
    training traffic come back worse, so the reconstruction error is the anomaly score."""

    def __init__(self, hidden=(32, 8, 32), max_iter=200, random_state=0):
        self.hidden = hidden
        self.max_iter = max_iter
        self.random_state = random_state

    def fit(self, X, y=None):
        self.net_ = MLPRegressor(
            hidden_layer_sizes=self.hidden,
            max_iter=self.max_iter,
            early_stopping=True,
            random_state=self.random_state,
        ).fit(X, X)
        return self

    def score_samples(self, X) -> np.ndarray:
        """Higher is more normal, as in IsolationForest."""
        X = np.asarray(X, dtype=float)
        return -((X - self.net_.predict(X)) ** 2).mean(axis=1)


def isolation_forest(with_ttl: bool = True) -> Pipeline:
    """Splits are drawn inside the fitting rows' range, so a value far beyond anything normal is
    isolated no faster than the most extreme normal flow. The autoencoder has no such ceiling."""
    forest = IsolationForest(n_estimators=200, n_jobs=-1, random_state=0)
    return Pipeline([("features", preprocessor(with_ttl)), ("model", forest)])


def autoencoder(with_ttl: bool = True) -> Pipeline:
    return Pipeline([("features", preprocessor(with_ttl)), ("model", Autoencoder())])


def detectors(with_ttl: bool = True) -> dict:
    return {"isolation_forest": isolation_forest(with_ttl), "autoencoder": autoencoder(with_ttl)}


def anomaly_scores(model, X: pd.DataFrame) -> np.ndarray:
    return -model.score_samples(X)


def _scored(name, with_ttl, valid: pd.DataFrame, scores, seed) -> dict:
    threshold = threshold_at_fpr(valid[LABEL], scores)
    low, high = bootstrap_interval(valid[LABEL], scores, threshold, seed=seed)
    return {
        "model": name,
        "with_ttl": with_ttl,
        "threshold": threshold,
        **binary_metrics(valid[LABEL], scores, threshold),
        "recall_low": low,
        "recall_high": high,
        "recall_by_category": recall_by_category(valid[CATEGORY], scores, threshold, NORMAL),
    }


def compare(splits: Splits, detectors_for=detectors, supervised_for=lightgbm, seed=0) -> list:
    rows = []
    for with_ttl in (True, False):
        check_no_leakage(splits, with_ttl)
        cols = columns(with_ttl)
        normal = splits.fit[splits.fit[LABEL] == 0]
        valid = splits.valid[cols]
        for name, model in detectors_for(with_ttl).items():
            model.fit(normal[cols])
            rows.append(_scored(name, with_ttl, splits.valid, anomaly_scores(model, valid), seed))
        supervised = supervised_for(with_ttl).fit(splits.fit[cols], splits.fit[LABEL])
        scores = attack_scores(supervised, valid)
        rows.append(_scored("lightgbm_supervised", with_ttl, splits.valid, scores, seed))
    return rows


def table(rows: list[dict]) -> str:
    lines = [f"{'model':<20} {'ttl':<4} {'recall@1%':>9} {'95% interval':>15} {'pr_auc':>7}"]
    for r in rows:
        interval = f"{r['recall_low']:.3f}-{r['recall_high']:.3f}"
        lines.append(
            f"{r['model']:<20} {'yes' if r['with_ttl'] else 'no':<4} {r['recall']:>9.3f} "
            f"{interval:>15} {r['pr_auc']:>7.3f}"
        )
    with_ttl = [r for r in rows if r["with_ttl"]]
    lines += ["", "recall per category at 1% FPR (with TTL):"]
    lines.append(f"{'category':<16}" + "".join(f" {r['model']:>19}" for r in with_ttl))
    for c in with_ttl[0]["recall_by_category"]:
        recalls = "".join(f" {r['recall_by_category'][c]:>19.3f}" for r in with_ttl)
        lines.append(f"{c:<16}{recalls}")
    return "\n".join(lines)


def run(train: pd.DataFrame, out: Path = REPORT) -> list[dict]:
    rows = compare(split_validation(train))
    write(rows, out)
    return rows


def main(argv: list[str]) -> None:
    if argv:
        sys.exit("usage: python -m nids.anomaly  (fits on the pinned training file)")
    print(table(run(load("train"))))
    print(f"\nwritten to {REPORT.relative_to(ROOT)}")


if __name__ == "__main__":
    main(sys.argv[1:])
