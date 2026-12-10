import re

import numpy as np
import pytest

from nids.evaluate import binary_metrics, bootstrap_interval, threshold_at_fpr

# 200 normal flows scored 0.00 .. 0.995, 4 attacks.
NORMAL = np.arange(200) / 200
ATTACKS = np.array([0.999, 0.993, 0.5, 0.1])
LABELS = np.r_[np.zeros(200, int), np.ones(4, int)]
SCORES = np.r_[NORMAL, ATTACKS]


def test_one_percent_of_200_normal_flows_is_two_alerts():
    t = threshold_at_fpr(LABELS, SCORES, 0.01)
    m = binary_metrics(LABELS, SCORES, t)
    assert m["fp"] == 2 and m["fpr"] == 0.01  # 0.99 and 0.995
    assert m["tp"] == 2 and m["recall"] == 0.5  # 0.999 and 0.993 caught
    assert m["alerts_per_10k_benign"] == 100


def test_ties_at_the_cut_never_go_over_the_limit():
    labels = np.r_[np.zeros(100, int), [1]]
    scores = np.r_[np.full(100, 0.7), 0.7]  # every flow ties
    t = threshold_at_fpr(labels, scores, 0.05)
    m = binary_metrics(labels, scores, t)
    assert m["fp"] == 0 and m["tp"] == 0  # flagging the tie would be 100 false positives


def test_constant_scores_catch_nothing():
    labels = np.r_[np.zeros(50, int), np.ones(5, int)]
    m = binary_metrics(labels, np.zeros(55), threshold_at_fpr(labels, np.zeros(55)))
    assert (m["tp"], m["fp"], m["recall"]) == (0, 0, 0.0)
    assert np.isnan(m["precision"])


def test_zero_fpr_flags_only_above_every_normal_score():
    t = threshold_at_fpr(LABELS, SCORES, 0.0)
    assert binary_metrics(LABELS, SCORES, t)["fp"] == 0
    assert binary_metrics(LABELS, SCORES, t)["tp"] == 1  # only 0.999 beats 0.995


def test_fpr_of_one_flags_everything():
    t = threshold_at_fpr(LABELS, SCORES, 1.0)
    assert binary_metrics(LABELS, SCORES, t)["recall"] == 1.0


def test_pr_auc_is_threshold_free():
    perfect = np.r_[np.zeros(200), np.ones(4)]
    assert binary_metrics(LABELS, perfect, 0.5)["pr_auc"] == 1.0
    assert binary_metrics(LABELS, perfect, 2.0)["pr_auc"] == 1.0


def test_no_attacks_gives_nan_recall_not_an_error():
    labels = np.zeros(10, int)
    m = binary_metrics(labels, np.arange(10.0), 5)
    assert np.isnan(m["recall"]) and m["fp"] == 5


@pytest.mark.parametrize(
    ("labels", "scores", "message"),
    [
        ([0, 1], [0.1], "don't line up"),
        ([0, 2], [0.1, 0.2], "0 (normal) or 1"),
        ([0, 1], [0.1, np.nan], "NaN"),
        ([0, 1], [np.inf, 0.2], "NaN or infinity"),
        ([1, 1], [0.1, 0.2], "no normal rows"),
    ],
)
def test_bad_input_is_refused(labels, scores, message):
    with pytest.raises(ValueError, match=re.escape(message)):
        threshold_at_fpr(labels, scores)
    with pytest.raises(ValueError, match=re.escape(message)):
        binary_metrics(labels, scores, 0.5)


@pytest.mark.parametrize("max_fpr", [-0.1, 1.5])
def test_max_fpr_outside_zero_one_is_refused(max_fpr):
    with pytest.raises(ValueError, match="between 0 and 1"):
        threshold_at_fpr(LABELS, SCORES, max_fpr)


def test_bootstrap_interval_contains_the_estimate_and_is_repeatable():
    rng = np.random.default_rng(1)
    labels = np.r_[np.zeros(1000, int), np.ones(400, int)]
    scores = np.r_[rng.random(1000), rng.random(400) + 0.3]
    t = threshold_at_fpr(labels, scores)
    recall = binary_metrics(labels, scores, t)["recall"]
    low, high = bootstrap_interval(labels, scores, t)
    assert low < recall < high and high - low < 0.15
    assert (low, high) == bootstrap_interval(labels, scores, t)


def test_bootstrap_without_attacks_is_nan():
    low, high = bootstrap_interval(np.zeros(5, int), np.arange(5.0), 1)
    assert np.isnan(low) and np.isnan(high)
