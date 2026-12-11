"""Day 7: why a flow was flagged.

SHAP values come from LightGBM's built-in TreeSHAP (`pred_contrib=True`), the same algorithm as
shap's TreeExplainer, so no extra dependency. They are in log-odds: per flow they add up, with
the base value, to the model's raw score. One-hot columns are summed back to the column they came
from, so a reason reads "proto = udp" rather than "proto_udp".

Flow values are whatever the sender put on the wire. Reason text is built only from known column
names and a capped, printable copy of the value, because it ends up on a dashboard.
"""

import math
import unicodedata

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.pipeline import Pipeline

from nids.data import CATEGORICAL

MAX_VALUE_TEXT = 24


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
