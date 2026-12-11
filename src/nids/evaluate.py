"""Day 4: scoring binary detectors the way an alert queue would feel them.

The threshold is picked on validation so that at most 1% of normal flows raise an alert, then
frozen. Recall at that threshold is the headline number. PR-AUC is reported alongside it because
it doesn't depend on the threshold.

Day 5 adds per-class scoring for the multi-class models: the common categories hide the rare ones
in any single number.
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
    return _resampled_recall(hits, rounds, np.random.default_rng(seed))


def _resampled_recall(hits: np.ndarray, rounds: int, rng) -> tuple[float, float]:
    recalls = rng.choice(hits, size=(rounds, len(hits)), replace=True).mean(axis=1)
    low, high = np.percentile(recalls, [2.5, 97.5])
    return float(low), float(high)


def class_metrics(true, predicted, classes, normal: str, rounds: int = 1000, seed: int = 0) -> dict:
    """Recall, precision and F1 per class, macro-F1 and the confusion matrix (rows are true
    classes, in the order of `classes`).

    For each attack class, `as_normal` is the share of its flows predicted as `normal`: those raise
    no alert at all, while a flow put in the wrong attack class still does. Recall gets a 95%
    bootstrap interval, resampling that class's rows. Macro-F1 averages the classes that occur in
    `true`; a class that occurs but is never predicted counts as F1 0.
    """
    true, predicted, classes = np.asarray(true), np.asarray(predicted), list(classes)
    if true.shape != predicted.shape or true.ndim != 1:
        raise ValueError(f"true {true.shape} and predicted {predicted.shape} don't line up")
    if not len(true):
        raise ValueError("nothing to score")
    if len(set(classes)) != len(classes) or normal not in classes:
        raise ValueError("classes must be distinct and include the normal class")
    unknown = (set(true) | set(predicted)) - set(classes)
    if unknown:
        raise ValueError(f"labels outside the known classes: {sorted(map(str, unknown))}")

    index = {c: i for i, c in enumerate(classes)}
    confusion = np.zeros((len(classes), len(classes)), dtype=int)
    np.add.at(confusion, ([index[c] for c in true], [index[c] for c in predicted]), 1)

    rng = np.random.default_rng(seed)
    per_class, f1s = {}, []
    for c, i in index.items():
        support, called, tp = int(confusion[i].sum()), int(confusion[:, i].sum()), confusion[i, i]
        recall = tp / support if support else float("nan")
        precision = tp / called if called else float("nan")
        if not support:
            f1 = float("nan")
        elif tp:
            f1 = 2 * precision * recall / (precision + recall)
        else:
            f1 = 0.0
        low, high = (
            _resampled_recall(predicted[true == c] == c, rounds, rng)
            if support
            else (float("nan"), float("nan"))
        )
        per_class[c] = {
            "support": support,
            "recall": float(recall),
            "recall_low": low,
            "recall_high": high,
            "precision": float(precision),
            "f1": float(f1),
        }
        if c != normal:
            per_class[c]["as_normal"] = (
                confusion[i, index[normal]] / support if support else float("nan")
            )
        if support:
            f1s.append(f1)
    return {
        "per_class": per_class,
        "macro_f1": float(np.mean(f1s)),
        "accuracy": float(np.trace(confusion) / len(true)),
        "classes": classes,
        "confusion": confusion.tolist(),
    }


def recall_by_category(categories, scores, threshold: float, normal: str) -> dict:
    """Share of each attack category's flows at or above the threshold. Normal is left out: at a
    threshold from threshold_at_fpr its share is the false-positive rate."""
    categories, scores = np.asarray(categories), np.asarray(scores, dtype=float)
    if categories.shape != scores.shape or categories.ndim != 1:
        raise ValueError(f"categories {categories.shape} and scores {scores.shape} don't line up")
    if not np.isfinite(scores).all():
        raise ValueError("scores contain NaN or infinity")
    flagged = scores >= threshold
    return {
        str(c): float(flagged[categories == c].mean())
        for c in sorted(set(categories.tolist()) - {normal})
    }
