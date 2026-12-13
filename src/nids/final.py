"""Day 9: the one scoring of the official test file.

Models are fitted on the fitting rows and the binary threshold is picked at 1% FPR on validation,
exactly as on days 4 and 5; nothing is chosen on test. So the test FPR is whatever the validation
threshold gives, and is reported rather than assumed to be 1%.

The official split has a different class mix from train, and some test rows repeat a training row
(same features and category). Every number is also given on the test rows that don't.

It runs once: if the report exists it refuses. Running again means deleting the report on purpose,
which git shows.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from nids.data import CATEGORY, FEATURES, LABEL, NORMAL, ROOT, load
from nids.evaluate import (
    binary_metrics,
    bootstrap_interval,
    class_metrics,
    recall_by_category,
    threshold_at_fpr,
)
from nids.features import check_no_leakage, columns, split_validation
from nids.models import attack_scores, lightgbm
from nids.multiclass import CLASSES
from nids.report import finite

REPORT = ROOT / "reports" / "test_results.json"


def weighted_lightgbm(with_ttl: bool = True):
    return lightgbm(with_ttl, class_weight="balanced")


def repeats_train(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """True for test rows whose features and category match a training row (ids differ, as in
    data.duplicates)."""
    cols = [*FEATURES, CATEGORY]
    keys = pd.util.hash_pandas_object(train[cols], index=False)
    return pd.util.hash_pandas_object(test[cols], index=False).isin(keys).to_numpy()


def _binary_on(test: pd.DataFrame, scores, threshold: float, seed: int) -> dict:
    """Metrics on one slice of the test file. A slice with no attack or no normal rows can't give
    both recall and FPR, so it's reported by size only."""
    if test[LABEL].nunique() < 2:
        return {"rows": len(test)}
    low, high = bootstrap_interval(test[LABEL], scores, threshold, seed=seed)
    return {
        "rows": len(test),
        **binary_metrics(test[LABEL], scores, threshold),
        "recall_low": low,
        "recall_high": high,
        "recall_by_category": recall_by_category(test[CATEGORY], scores, threshold, NORMAL),
    }


def binary(splits, test, repeats, model_for=lightgbm, seed: int = 0) -> list[dict]:
    rows = []
    for with_ttl in (True, False):
        check_no_leakage(splits, with_ttl)
        cols = columns(with_ttl)
        model = model_for(with_ttl).fit(splits.fit[cols], splits.fit[LABEL])
        valid_scores = attack_scores(model, splits.valid[cols])
        threshold = threshold_at_fpr(splits.valid[LABEL], valid_scores)
        scores = attack_scores(model, test[cols])
        rows.append(
            {
                "with_ttl": with_ttl,
                "threshold": threshold,
                "valid_recall": binary_metrics(splits.valid[LABEL], valid_scores, threshold)[
                    "recall"
                ],
                "test": _binary_on(test, scores, threshold, seed),
                "test_new_rows": _binary_on(test[~repeats], scores[~repeats], threshold, seed),
            }
        )
    return rows


def _classes_on(true: pd.Series, predicted, seed: int) -> dict:
    if true.empty:
        return {"rows": 0}
    return {"rows": len(true), **class_metrics(true, predicted, CLASSES, NORMAL, seed=seed)}


def categories(splits, test, repeats, model_for=weighted_lightgbm, seed: int = 0) -> list[dict]:
    rows = []
    for with_ttl in (True, False):
        check_no_leakage(splits, with_ttl)
        cols = columns(with_ttl)
        model = model_for(with_ttl).fit(splits.fit[cols], splits.fit[CATEGORY])
        predicted = model.predict(test[cols])
        rows.append(
            {
                "with_ttl": with_ttl,
                "test": _classes_on(test[CATEGORY], predicted, seed),
                "test_new_rows": _classes_on(test[CATEGORY][~repeats], predicted[~repeats], seed),
            }
        )
    return rows


def score_once(
    train: pd.DataFrame,
    test: pd.DataFrame,
    out: Path = REPORT,
    binary_for=lightgbm,
    categories_for=weighted_lightgbm,
) -> dict:
    if out.exists():
        raise FileExistsError(
            f"{out.name} exists: the test file has been scored. Delete it only if you mean to "
            "score it again, and say why in the commit."
        )
    splits = split_validation(train)
    repeats = repeats_train(train, test)
    result = {
        "test_rows": len(test),
        "test_rows_repeating_train": int(repeats.sum()),
        "binary": binary(splits, test, repeats, binary_for),
        "multiclass": categories(splits, test, repeats, categories_for),
    }
    text = json.dumps(finite(result), indent=2, allow_nan=False) + "\n"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x") as f:  # exclusive create: never replaces a result written meanwhile
        f.write(text)
    return result


def _num(metrics: dict, key: str, fmt: str) -> str:
    value = metrics.get(key)
    return "n/a" if value is None else format(value, fmt)


def table(result: dict) -> str:
    repeats = result["test_rows_repeating_train"]
    lines = [
        f"test rows: {result['test_rows']:,} ({repeats:,} repeat train)",
        "",
        f"{'binary LightGBM':<16} {'ttl':<4} {'valid rec':>9} {'test rec':>9} {'95% interval':>13}"
        f" {'test fpr':>8} {'new-row rec':>11} {'new fpr':>7}",
    ]
    for r in result["binary"]:
        t, n = r["test"], r["test_new_rows"]
        interval = f"{_num(t, 'recall_low', '.3f')}-{_num(t, 'recall_high', '.3f')}"
        lines.append(
            f"{'':<16} {'yes' if r['with_ttl'] else 'no':<4} {r['valid_recall']:>9.3f} "
            f"{_num(t, 'recall', '.3f'):>9} {interval:>13} {_num(t, 'fpr', '.4f'):>8} "
            f"{_num(n, 'recall', '.3f'):>11} {_num(n, 'fpr', '.4f'):>7}"
        )
    lines += ["", f"{'weighted LightGBM':<18} {'ttl':<4} {'macro_f1':>8} {'new rows':>8}"]
    for r in result["multiclass"]:
        ttl = "yes" if r["with_ttl"] else "no"
        everything = _num(r["test"], "macro_f1", ".3f")
        lines.append(
            f"{'':<18} {ttl:<4} {everything:>8} {_num(r['test_new_rows'], 'macro_f1', '.3f'):>8}"
        )
    return "\n".join(lines)


def main(argv: list[str]) -> None:
    if argv:
        sys.exit("usage: python -m nids.final  (scores the pinned test file, once)")
    try:
        result = score_once(load("train"), load("test"))
    except FileExistsError as exc:
        sys.exit(str(exc))
    print(table(result))
    print(f"\nwritten to {REPORT.relative_to(ROOT)}")


if __name__ == "__main__":
    main(sys.argv[1:])
