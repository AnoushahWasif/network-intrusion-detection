"""Day 4: scoring binary detectors the way an alert queue would feel them.

The threshold is picked on validation so that at most 1% of normal flows raise an alert, then
frozen. Recall at that threshold is the headline number. PR-AUC is reported alongside it because
it doesn't depend on the threshold.
"""

import numpy as np
from sklearn.metrics import average_precision_score

MAX_FPR = 0.01


def _checked(labels, scores) -> tuple[np.ndarray, np.ndarray]:
    labels, scores = np.asarray(labels), np.asarray(scores, dtype=float)
    if labels.shape != scores.shape or labels.ndim != 1:
        raise ValueError(f"labels {labels.shape} and scores {scores.shape} don't line up")
    if not np.isin(labels, (0, 1)).all():
        raise ValueError("labels must be 0 (normal) or 1 (attack)")
    if not np.isfinite(scores).all():
        raise ValueError("scores contain NaN or infinity")
    if not (labels == 0).any():
        raise ValueError("no normal rows: a false-positive rate can't be measured")
    return labels.astype(int), scores


def threshold_at_fpr(labels, scores, max_fpr: float = MAX_FPR) -> float:
    """The lowest threshold (flag when score >= threshold) with at most floor(max_fpr * normal
    rows) false positives. Flows tied at the cut are all flagged or all not, so the limit holds
    even when many normal flows share one score."""
    if not 0 <= max_fpr <= 1:
        raise ValueError(f"max_fpr must be between 0 and 1, got {max_fpr}")
    labels, scores = _checked(labels, scores)
    normal = np.sort(scores[labels == 0])[::-1]
    allowed = int(np.floor(max_fpr * len(normal)))
    if allowed >= len(normal):
        return -np.inf
    # Flag only scores above the first normal score that may not be flagged.
    return float(np.nextafter(normal[allowed], np.inf))


def binary_metrics(labels, scores, threshold: float) -> dict:
    labels, scores = _checked(labels, scores)
    flagged = scores >= threshold
    tp = int((flagged & (labels == 1)).sum())
    fp = int((flagged & (labels == 0)).sum())
    attacks, normal = int((labels == 1).sum()), int((labels == 0).sum())
    return {
        "recall": tp / attacks if attacks else float("nan"),
        "fpr": fp / normal,
        "precision": tp / (tp + fp) if tp + fp else float("nan"),
        "alerts_per_10k_benign": 10_000 * fp / normal,
        "pr_auc": float(average_precision_score(labels, scores)) if attacks else float("nan"),
        "tp": tp,
        "fp": fp,
        "fn": attacks - tp,
        "tn": normal - fp,
    }


def bootstrap_interval(
    labels, scores, threshold: float, rounds: int = 1000, seed: int = 0
) -> tuple[float, float]:
    """95% interval for recall at a fixed threshold, resampling attack rows."""
    labels, scores = _checked(labels, scores)
    hits = scores[labels == 1] >= threshold
    if not len(hits):
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    recalls = rng.choice(hits, size=(rounds, len(hits)), replace=True).mean(axis=1)
    low, high = np.percentile(recalls, [2.5, 97.5])
    return float(low), float(high)
