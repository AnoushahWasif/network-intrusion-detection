"""Day 5: which kind of attack? Predict the category (Normal or one of 9 attacks).

Same grouped validation split and preprocessor as day 4. A flow's predicted category is the most
likely class; no alert budget here, because the question is which attacks get confused with which.
`as_normal` per category is the part that matters for an alert queue: those flows raise nothing.
"""

import json
import math
import sys
from pathlib import Path

import pandas as pd

from nids.data import CATEGORIES, CATEGORY, NORMAL, ROOT, load
from nids.evaluate import class_metrics
from nids.features import Splits, check_no_leakage, columns, split_validation
from nids.models import baselines, lightgbm, random_forest

REPORT = ROOT / "reports" / "multiclass_validation.json"
CLASSES = [NORMAL, *sorted(CATEGORIES - {NORMAL})]


def all_models(with_ttl: bool = True) -> dict:
    """The day 4 models work unchanged with category labels. LightGBM runs twice to see whether
    class weights help the rare categories or only move the errors."""
    base = baselines(with_ttl)
    return {
        "majority": base["majority"],
        "logistic_regression": base["logistic_regression"],
        "random_forest": random_forest(with_ttl),
        "lightgbm": lightgbm(with_ttl),
        "lightgbm_weighted": lightgbm(with_ttl, class_weight="balanced"),
    }


def compare(splits: Splits, models_for=all_models, seed: int = 0) -> list[dict]:
    rows = []
    for with_ttl in (True, False):
        check_no_leakage(splits, with_ttl)
        fit, valid = splits.fit[columns(with_ttl)], splits.valid[columns(with_ttl)]
        for name, model in models_for(with_ttl).items():
            model.fit(fit, splits.fit[CATEGORY])
            predicted = model.predict(valid)
            metrics = class_metrics(splits.valid[CATEGORY], predicted, CLASSES, NORMAL, seed=seed)
            rows.append({"model": name, "with_ttl": with_ttl, **metrics})
    return rows


def table(rows: list[dict]) -> str:
    """Macro-F1 per model, then recall per category for every model, with TTL."""
    lines = [f"{'model':<20} {'ttl':<4} {'macro_f1':>8} {'accuracy':>8}"]
    for r in rows:
        lines.append(
            f"{r['model']:<20} {'yes' if r['with_ttl'] else 'no':<4} "
            f"{r['macro_f1']:>8.3f} {r['accuracy']:>8.3f}"
        )
    with_ttl = [r for r in rows if r["with_ttl"]]
    lines += ["", "recall per category (with TTL):", f"{'category':<16}"]
    lines[-1] += "".join(f" {r['model']:>19}" for r in with_ttl)
    for c in CLASSES:
        recalls = "".join(f" {r['per_class'][c]['recall']:>19.3f}" for r in with_ttl)
        lines.append(f"{c:<16}{recalls}")
    return "\n".join(lines)


def _finite(value):
    if isinstance(value, dict):
        return {k: _finite(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_finite(v) for v in value]
    return value if not isinstance(value, float) or math.isfinite(value) else None


def run(train: pd.DataFrame, out: Path = REPORT) -> list[dict]:
    rows = compare(split_validation(train))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(_finite(rows), indent=2, allow_nan=False) + "\n")
    return rows


def main(argv: list[str]) -> None:
    if argv:
        sys.exit("usage: python -m nids.multiclass  (fits on the pinned training file)")
    print(table(run(load("train"))))
    print(f"\nwritten to {REPORT.relative_to(ROOT)}")


if __name__ == "__main__":
    main(sys.argv[1:])
