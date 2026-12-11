"""Day 7: why a flow was flagged.

SHAP values come from LightGBM's built-in TreeSHAP (`pred_contrib=True`), the same algorithm as
shap's TreeExplainer, so no extra dependency. They are in log-odds: per flow they add up, with
the base value, to the model's raw score. One-hot columns are summed back to the column they came
from, so a reason reads "proto = udp" rather than "proto_udp".

Flow values are whatever the sender put on the wire. Reason text is built only from known column
names and a capped, printable copy of the value, because it ends up on a dashboard.
"""

import math
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.pipeline import Pipeline

from nids.data import CATEGORICAL, CATEGORY, LABEL, NORMAL, ROOT, load
from nids.evaluate import threshold_at_fpr
from nids.features import Splits, check_no_leakage, columns, split_validation
from nids.models import attack_scores, lightgbm
from nids.report import write

MAX_VALUE_TEXT = 24
REPORT = ROOT / "reports" / "shap_validation.json"
TOP_SHARES = 3


def _parts(model) -> tuple:
    if not isinstance(model, Pipeline) or not isinstance(model[-1], LGBMClassifier):
        raise TypeError("expected a pipeline ending in LGBMClassifier (models.lightgbm)")
    if not hasattr(model[-1], "booster_"):
        raise ValueError("the model isn't fitted")
    if len(model[-1].classes_) != 2:
        raise ValueError("reasons are for the binary detector (attack vs normal)")
    return model[:-1], model[-1]


def _source(name: str) -> str:
    """proto_tcp -> proto; numeric columns map to themselves."""
    for col in CATEGORICAL:
        if name.startswith(f"{col}_"):
            return col
    return name


def contributions(model, X: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """SHAP value per flow and source column (log-odds towards attack), and the base value."""
    features, booster = _parts(model)
    encoded = features.transform(X)
    raw = booster.predict(encoded, pred_contrib=True)
    names = features.get_feature_names_out()
    per_column = pd.DataFrame(raw[:, :-1], columns=names, index=X.index)
    grouped = per_column.T.groupby(_source, sort=False).sum().T
    return grouped, raw[:, -1]


def value_text(value) -> str:
    """A flow value as short printable text: numbers rounded, strings stripped of control and
    format characters (bidi overrides included), then capped."""
    if isinstance(value, bool | np.bool_):
        return str(bool(value))
    if isinstance(value, int | np.integer):
        return str(int(value))
    if isinstance(value, float | np.floating):
        return f"{value:.4g}" if math.isfinite(value) else "n/a"
    text = "".join(ch for ch in str(value) if unicodedata.category(ch)[0] != "C")
    return text if len(text) <= MAX_VALUE_TEXT else text[: MAX_VALUE_TEXT - 1] + "…"


def reasons(contrib: pd.Series, flow: pd.Series, top: int = 3) -> list[dict]:
    """The `top` columns pushing hardest towards attack, largest first. Columns pushing towards
    normal are left out: the question is why the alert fired."""
    if top < 1:
        raise ValueError("top must be at least 1")
    towards_attack = contrib[contrib > 0].sort_values(ascending=False, kind="stable").head(top)
    return [
        {
            "feature": col,
            "value": value_text(flow[col]),
            "push": float(push),
            "text": f"{col} = {value_text(flow[col])} (+{push:.2f})",
        }
        for col, push in towards_attack.items()
    ]


def explain(model, X: pd.DataFrame, top: int = 3) -> list[list[dict]]:
    """Top reasons for each flow in X, in order."""
    contrib, _ = contributions(model, X)
    return [reasons(contrib.iloc[i], X.iloc[i], top) for i in range(len(X))]


def importance(contrib: pd.DataFrame) -> dict:
    """Mean |SHAP| per column, largest first."""
    return contrib.abs().mean().sort_values(ascending=False, kind="stable").to_dict()


def top_reason_shares(contrib: pd.DataFrame, n: int = TOP_SHARES) -> dict:
    """How often each column is a flow's strongest push towards attack, for the n most common."""
    if contrib.empty:
        return {}
    top = contrib.idxmax(axis=1)
    return top.value_counts(normalize=True).head(n).to_dict()


def alert_reasons(contrib: pd.DataFrame, flows: pd.DataFrame, category, flagged) -> dict:
    """For the flagged flows: the most common top reasons per attack category and among false
    alarms, and the first alert of each category with its reasons. A category with no alerts
    gets empty shares and no example."""
    by_category, examples = {}, {}
    for c in sorted(set(category) - {NORMAL}):
        hits = np.flatnonzero(flagged & (category == c))
        by_category[c] = top_reason_shares(contrib.iloc[hits])
        if len(hits):
            examples[c] = reasons(contrib.iloc[hits[0]], flows.iloc[hits[0]])
    false_alarms = np.flatnonzero(flagged & (category == NORMAL))
    return {
        "top_reason_by_category": by_category,
        "top_reason_false_alarms": top_reason_shares(contrib.iloc[false_alarms]),
        "example_alerts": examples,
    }


def summarise(splits: Splits, model_for=lightgbm, seed: int = 0) -> list[dict]:
    """Per TTL setting: global importance on validation, and for the alerts at the 1%-FPR
    threshold the most common top reason per attack category and among false alarms, with the
    first alert of each category as an example."""
    rows = []
    for with_ttl in (True, False):
        check_no_leakage(splits, with_ttl)
        cols = columns(with_ttl)
        model = model_for(with_ttl).fit(splits.fit[cols], splits.fit[LABEL])
        valid = splits.valid[cols]
        scores = attack_scores(model, valid)
        threshold = threshold_at_fpr(splits.valid[LABEL], scores)
        contrib, base = contributions(model, valid)
        flagged = scores >= threshold
        rows.append(
            {
                "with_ttl": with_ttl,
                "threshold": threshold,
                "base_value": float(np.mean(base)),
                "alerts": int(flagged.sum()),
                "false_alarms": int((flagged & (splits.valid[LABEL] == 0).to_numpy()).sum()),
                "importance": importance(contrib),
                **alert_reasons(contrib, valid, splits.valid[CATEGORY].to_numpy(), flagged),
            }
        )
    return rows


def table(rows: list[dict], n: int = 10) -> str:
    lines = []
    for r in rows:
        ttl = "with" if r["with_ttl"] else "without"
        lines.append(f"mean |SHAP|, {ttl} TTL ({r['alerts']} alerts, {r['false_alarms']} false):")
        for col, value in list(r["importance"].items())[:n]:
            lines.append(f"  {col:<20} {value:.3f}")
        lines.append("  most common top reason per category:")
        for c, shares in r["top_reason_by_category"].items():
            top = ", ".join(f"{col} {share:.0%}" for col, share in shares.items()) or "no alerts"
            lines.append(f"    {c:<16} {top}")
        alarms = ", ".join(f"{c} {v:.0%}" for c, v in r["top_reason_false_alarms"].items())
        lines.append(f"    {'false alarms':<16} {alarms or 'none'}")
        lines.append("")
    return "\n".join(lines).rstrip()


def run(train: pd.DataFrame, out: Path = REPORT) -> list[dict]:
    rows = summarise(split_validation(train))
    write(rows, out)
    return rows


def main(argv: list[str]) -> None:
    if argv:
        sys.exit("usage: python -m nids.explain  (fits on the pinned training file)")
    print(table(run(load("train"))))
    print(f"\nwritten to {REPORT.relative_to(ROOT)}")


if __name__ == "__main__":
    main(sys.argv[1:])
