"""Follow-up to day 9: can a small sample of normal flows from the new network restore the
false-alarm budget?

The validation threshold gives about five times the planned false alarms on the test file. Here
the model stays as it is and only the threshold is set again, on n test flows treated as normal,
then measured on other test flows. The test file was already scored once by nids.final; this
doesn't replace that result.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from nids.data import LABEL, ROOT, load
from nids.evaluate import threshold_at_fpr
from nids.features import check_no_leakage, columns, split_validation
from nids.models import attack_scores, lightgbm
from nids.report import write

REPORT = ROOT / "reports" / "test_recalibration.json"
SIZES = (100, 300, 1_000, 3_000, 10_000)
# Share of the "normal" sample that is really attacks, tried at one size.
ATTACK_SHARES = (0.005, 0.01, 0.05)
ATTACK_SHARES_AT = 3_000
SETTINGS = [(n, 0.0) for n in SIZES] + [(ATTACK_SHARES_AT, s) for s in ATTACK_SHARES]


def split_copies(df: pd.DataFrame, rng) -> np.ndarray:
    """A random half of the distinct flows, as a row mask. Copies of a flow get the same score, so
    having one on both sides would make the sample look better than it is."""
    keys = pd.util.hash_pandas_object(df[columns(with_ttl=False)], index=False)
    codes, distinct = pd.factorize(keys)
    return (rng.random(len(distinct)) < 0.5)[codes]


def sample_threshold(rng, normal, attacks, n: int, attack_share: float = 0.0) -> float:
    """The 1%-FPR threshold from n scores all taken to be normal, though attack_share of them
    are attacks."""
    hidden = round(n * attack_share)
    if n - hidden > len(normal) or hidden > len(attacks):
        raise ValueError(
            f"can't draw {n - hidden} normal and {hidden} attack flows from "
            f"{len(normal)} and {len(attacks)}"
        )
    sample = np.concatenate(
        [rng.choice(normal, n - hidden, replace=False), rng.choice(attacks, hidden, replace=False)]
    )
    return threshold_at_fpr(np.zeros(n, dtype=int), sample)


def _spread(values) -> dict:
    low, median, high = np.percentile(values, [5, 50, 95])
    return {"median": float(median), "p5": float(low), "p95": float(high)}


def study(
    test: pd.DataFrame, scores, threshold: float, settings=SETTINGS, splits=10, draws=20, seed=0
) -> list[dict]:
    """FPR and recall at the old threshold (first row) and at recalibrated ones. Each split
    halves the test file with copies of a flow on one side: samples come from one half, and the
    rates are measured on the other."""
    scores, attack = np.asarray(scores), (test[LABEL] == 1).to_numpy()
    rng = np.random.default_rng(seed)
    results = {setting: [] for setting in [None, *settings]}
    for _ in range(splits):
        in_pool = split_copies(test, rng)
        pool = scores[in_pool & ~attack], scores[in_pool & attack]
        held = scores[~in_pool & ~attack], scores[~in_pool & attack]

        def rates(t, held=held):
            return (held[0] >= t).mean(), (held[1] >= t).mean()

        results[None].append(rates(threshold))
        for n, share in settings:
            for _ in range(draws):
                results[n, share].append(rates(sample_threshold(rng, *pool, n, share)))
    rows = []
    for setting, measured in results.items():
        fpr, recall = np.array(measured).T
        n, share = setting or (0, 0.0)
        rows.append(
            {
                "sample": n,
                "attack_share": share,
                "fpr": _spread(fpr),
                "recall": _spread(recall),
                "share_of_draws_over_2pct_fpr": float((fpr > 0.02).mean()),
            }
        )
    return rows


def table(rows: list[dict]) -> str:
    lines = [f"{'sample':>7} {'attacks in it':>13} {'FPR (5-95%)':>22} {'recall (5-95%)':>22}"]
    for r in rows:
        cells = [
            f"{r[k]['median']:.3f} ({r[k]['p5']:.3f}-{r[k]['p95']:.3f})" for k in ("fpr", "recall")
        ]
        lines.append(
            f"{r['sample'] or 'none':>7} {r['attack_share']:>13.1%} {cells[0]:>22} {cells[1]:>22}"
        )
    return "\n".join(lines)


def run(
    train: pd.DataFrame, test: pd.DataFrame, out: Path = REPORT, model_for=lightgbm, **options
) -> list[dict]:
    splits = split_validation(train)
    check_no_leakage(splits, with_ttl=False)
    cols = columns(with_ttl=False)
    model = model_for(with_ttl=False).fit(splits.fit[cols], splits.fit[LABEL])
    threshold = threshold_at_fpr(splits.valid[LABEL], attack_scores(model, splits.valid[cols]))
    rows = study(test, attack_scores(model, test[cols]), threshold, **options)
    write(rows, out)
    return rows


def main(argv: list[str]) -> None:
    if argv:
        sys.exit("usage: python -m nids.recalibrate  (fits on the pinned training file)")
    print(table(run(load("train"), load("test"))))
    print(f"\nwritten to {REPORT.relative_to(ROOT)}")


if __name__ == "__main__":
    main(sys.argv[1:])
