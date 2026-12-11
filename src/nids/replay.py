"""Day 8: the logic behind the replay dashboard, kept out of Streamlit so it can be tested.

The dashboard replays the validation flows, not the official test file: the test file is scored
once, on day 9, and replaying it with its labels on screen would be scoring it early. The model
never trained on these flows (split_validation keeps every copy of a flow on one side).

Nothing is saved or loaded. The detector is fitted when the dashboard starts, so there's no model
file to swap (threat model, tampering).
"""

from dataclasses import dataclass

import pandas as pd
from sklearn.pipeline import Pipeline

from nids.data import CATEGORICAL, CATEGORY, ID, LABEL, NORMAL
from nids.evaluate import threshold_at_fpr
from nids.explain import contributions, reasons, value_text
from nids.features import check_no_leakage, columns, split_validation
from nids.models import attack_scores, lightgbm

MAX_BATCH = 1000
TOP_REASONS = 3
CAUGHT, FALSE_ALARM, MISSED, PASSED = "caught", "false alarm", "missed", "passed"
SCORED = [ID, *CATEGORICAL, "score", "alert", CATEGORY, "outcome", "reasons"]


@dataclass(frozen=True)
class Detector:
    model: Pipeline
    threshold: float
    with_ttl: bool

    @property
    def columns(self) -> list[str]:
        return columns(self.with_ttl)


def replay_order(flows: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """The training file starts with 47,911 normal flows in a row, so the replay shuffles once,
    with a fixed seed: the same order on every run, and a mix closer to live traffic."""
    return flows.sample(frac=1, random_state=seed).reset_index(drop=True)


def build(
    train: pd.DataFrame, with_ttl: bool = False, seed: int = 0, model_for=lightgbm
) -> tuple[Detector, pd.DataFrame]:
    """Fit on the fitting rows, threshold at 1% FPR on validation, and return the detector with
    the validation flows in replay order. Without TTL by default: day 7 found the TTL model's
    reasons are almost all "sttl", which tells an analyst nothing."""
    splits = split_validation(train, seed=seed)
    check_no_leakage(splits, with_ttl)
    cols = columns(with_ttl)
    model = model_for(with_ttl).fit(splits.fit[cols], splits.fit[LABEL])
    threshold = threshold_at_fpr(splits.valid[LABEL], attack_scores(model, splits.valid[cols]))
    return Detector(model, threshold, with_ttl), replay_order(splits.valid, seed)


def batch(flows: pd.DataFrame, position: int, size: int) -> pd.DataFrame:
    """The next `size` flows from `position`; empty once the replay is over."""
    if not 1 <= size <= MAX_BATCH:
        raise ValueError(f"batch size must be 1 to {MAX_BATCH}, got {size}")
    if position < 0:
        raise ValueError(f"position can't be negative, got {position}")
    return flows.iloc[position : position + size]


def _outcome(alert: bool, attack: bool) -> str:
    if alert:
        return CAUGHT if attack else FALSE_ALARM
    return MISSED if attack else PASSED


def score(detector: Detector, flows: pd.DataFrame) -> pd.DataFrame:
    """One row per flow: score, alert, true category, outcome, and the top reasons for alerts.
    Text that came from the flow goes through value_text, since the sender chose it."""
    missing = sorted({ID, CATEGORY, LABEL, *detector.columns} - set(flows.columns))
    if missing:
        raise ValueError(f"flows are missing columns {missing}")
    if flows.empty:
        return pd.DataFrame(columns=SCORED)
    X = flows[detector.columns]
    scores = attack_scores(detector.model, X)
    alert = scores >= detector.threshold
    attack = flows[LABEL].to_numpy() == 1
    out = pd.DataFrame(
        {
            ID: flows[ID].to_numpy(),
            **{c: [value_text(v) for v in flows[c]] for c in CATEGORICAL},
            "score": scores,
            "alert": alert,
            CATEGORY: [value_text(v) for v in flows[CATEGORY]],
            "outcome": [_outcome(a, b) for a, b in zip(alert, attack, strict=True)],
            "reasons": "",
        }
    )
    if alert.any():
        flagged = X[alert]
        contrib, _ = contributions(detector.model, flagged)
        out.loc[alert, "reasons"] = [
            "; ".join(r["text"] for r in reasons(contrib.iloc[i], flagged.iloc[i], TOP_REASONS))
            for i in range(len(flagged))
        ]
    return out


def tally(scored: pd.DataFrame) -> dict:
    """Running counts over everything replayed so far."""
    outcome = scored["outcome"]
    attacks = scored[scored[CATEGORY] != NORMAL]
    return {
        "flows": len(scored),
        "alerts": int(scored["alert"].sum()),
        CAUGHT: int((outcome == CAUGHT).sum()),
        FALSE_ALARM: int((outcome == FALSE_ALARM).sum()),
        MISSED: int((outcome == MISSED).sum()),
        "by_category": {
            c: {"flows": len(g), "caught": int(g["alert"].sum())}
            for c, g in attacks.groupby(CATEGORY, sort=True)
        },
    }
