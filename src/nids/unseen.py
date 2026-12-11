"""Day 6: how the supervised detector does on an attack category it was never trained on.

For each attack category, LightGBM is refitted without that category's fitting rows, its threshold
set at 1% FPR on validation, and its recall measured on that category's validation flows. That is
the situation anomaly detection is meant for; the anomaly detectors never see any attack, so their
per-category recall (anomaly.py) is the comparison.
"""

import sys
from pathlib import Path

import pandas as pd

from nids.data import CATEGORY, LABEL, NORMAL, ROOT, load
from nids.evaluate import bootstrap_interval, recall_by_category, threshold_at_fpr
from nids.features import Splits, check_no_leakage, columns, split_validation
from nids.models import attack_scores, lightgbm
from nids.report import write

REPORT = ROOT / "reports" / "unseen_validation.json"


def _recall_on(splits: Splits, category: str, scores, seed: int) -> tuple[float, float, float]:
    """Recall on one category's validation flows at the 1%-FPR threshold, with its interval."""
    keep = splits.valid[CATEGORY].isin([NORMAL, category]).to_numpy()
    labels, kept = splits.valid[LABEL].to_numpy()[keep], scores[keep]
    threshold = threshold_at_fpr(labels, kept)
    low, high = bootstrap_interval(labels, kept, threshold, seed=seed)
    return float((kept[labels == 1] >= threshold).mean()), low, high


def compare(splits: Splits, model_for=lightgbm, categories=None, seed: int = 0) -> list[dict]:
    present = sorted(set(splits.valid[CATEGORY]) - {NORMAL})
    categories = present if categories is None else list(categories)
    wrong = [c for c in categories if c not in present]
    if wrong:
        raise ValueError(f"not an attack category in the validation rows: {wrong}")
    rows = []
    for with_ttl in (True, False):
        check_no_leakage(splits, with_ttl)
        cols = columns(with_ttl)
        valid = splits.valid[cols]
        full = model_for(with_ttl).fit(splits.fit[cols], splits.fit[LABEL])
        full_scores = attack_scores(full, valid)
        threshold = threshold_at_fpr(splits.valid[LABEL], full_scores)
        seen = recall_by_category(splits.valid[CATEGORY], full_scores, threshold, NORMAL)
        for category in categories:
            fit = splits.fit[splits.fit[CATEGORY] != category]
            model = model_for(with_ttl).fit(fit[cols], fit[LABEL])
            recall, low, high = _recall_on(splits, category, attack_scores(model, valid), seed)
            rows.append(
                {
                    "category": category,
                    "with_ttl": with_ttl,
                    "dropped_fitting_rows": len(splits.fit) - len(fit),
                    "validation_rows": int((splits.valid[CATEGORY] == category).sum()),
                    "recall_seen": seen[category],
                    "recall_unseen": recall,
                    "recall_unseen_low": low,
                    "recall_unseen_high": high,
                }
            )
    return rows


def table(rows: list[dict]) -> str:
    lines = [f"{'category':<16} {'ttl':<4} {'seen':>6} {'unseen':>7} {'95% interval':>15}"]
    for r in rows:
        interval = f"{r['recall_unseen_low']:.3f}-{r['recall_unseen_high']:.3f}"
        lines.append(
            f"{r['category']:<16} {'yes' if r['with_ttl'] else 'no':<4} {r['recall_seen']:>6.3f} "
            f"{r['recall_unseen']:>7.3f} {interval:>15}"
        )
    return "\n".join(lines)


def run(train: pd.DataFrame, out: Path = REPORT) -> list[dict]:
    rows = compare(split_validation(train))
    write(rows, out)
    return rows


def main(argv: list[str]) -> None:
    if argv:
        sys.exit("usage: python -m nids.unseen  (fits on the pinned training file)")
    print(table(run(load("train"))))
    print(f"\nwritten to {REPORT.relative_to(ROOT)}")


if __name__ == "__main__":
    main(sys.argv[1:])
