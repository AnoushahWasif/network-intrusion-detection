import math
import re

import numpy as np
import pytest

from nids.evaluate import (
    binary_metrics,
    bootstrap_interval,
    class_metrics,
    recall_by_category,
    threshold_at_fpr,
)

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


CLASSES = ["Normal", "Exploits", "DoS", "Worms"]


def test_class_metrics_by_hand():
    true = ["Normal"] * 4 + ["Exploits"] * 4 + ["DoS"] * 2
    pred = ["Normal", "Normal", "Normal", "Exploits"] + ["Exploits", "Exploits", "DoS", "Normal"]
    pred += ["DoS", "Exploits"]
    m = class_metrics(true, pred, CLASSES, "Normal")
    ex = m["per_class"]["Exploits"]
    assert ex["support"] == 4 and ex["recall"] == 0.5
    assert ex["precision"] == 0.5  # 2 of the 4 flows called Exploits are
    assert ex["f1"] == pytest.approx(0.5)
    assert ex["as_normal"] == 0.25  # one Exploits flow raised no alert
    assert m["per_class"]["DoS"]["as_normal"] == 0
    assert "as_normal" not in m["per_class"]["Normal"]
    assert m["accuracy"] == pytest.approx(0.6)
    assert m["confusion"][1] == [1, 2, 1, 0]  # Exploits row
    assert np.sum(m["confusion"]) == len(true)


def test_class_with_no_rows_is_nan_and_left_out_of_macro_f1():
    true, pred = ["Normal", "DoS"], ["Normal", "DoS"]
    m = class_metrics(true, pred, CLASSES, "Normal")
    worms = m["per_class"]["Worms"]
    assert worms["support"] == 0
    assert all(math.isnan(worms[k]) for k in ("recall", "precision", "f1", "as_normal"))
    assert math.isnan(worms["recall_low"])
    assert m["macro_f1"] == 1.0


def test_class_never_predicted_counts_as_zero_f1():
    true, pred = ["Normal", "Normal", "Worms"], ["Normal", "Normal", "Normal"]
    m = class_metrics(true, pred, CLASSES, "Normal")
    worms = m["per_class"]["Worms"]
    assert worms["recall"] == 0 and worms["f1"] == 0 and worms["as_normal"] == 1
    assert math.isnan(worms["precision"])
    assert m["macro_f1"] == pytest.approx((0.8 + 0) / 2)


def test_class_interval_contains_recall_and_narrows_with_more_rows():
    def width(n):
        true = ["Worms"] * n + ["Normal"]
        pred = ["Worms" if i % 3 else "Normal" for i in range(n)] + ["Normal"]
        w = class_metrics(true, pred, CLASSES, "Normal")["per_class"]["Worms"]
        assert w["recall_low"] <= w["recall"] <= w["recall_high"]
        return w["recall_high"] - w["recall_low"]

    assert width(30) > width(3000)


def test_class_metrics_are_repeatable_with_a_seed():
    true = ["Normal", "DoS", "DoS", "DoS", "Worms", "Worms"]
    pred = ["Normal", "DoS", "Normal", "DoS", "Worms", "DoS"]
    present = ["Normal", "DoS", "Worms"]  # NaN for an empty class would never compare equal
    first = class_metrics(true, pred, present, "Normal", seed=3)
    assert first == class_metrics(true, pred, present, "Normal", seed=3)


@pytest.mark.parametrize(
    "true, pred, classes, message",
    [
        (["Normal"], ["Normal", "DoS"], CLASSES, "line up"),
        ([], [], CLASSES, "nothing to score"),
        (["Normal"], ["Fuzzers"], CLASSES, "outside the known classes"),
        (["normal"], ["Normal"], CLASSES, "outside the known classes"),
        ([None], ["Normal"], CLASSES, "outside the known classes"),
        (["Normal"], ["Normal"], ["Normal", "DoS", "DoS"], "distinct"),
        (["DoS"], ["DoS"], ["DoS", "Worms"], "normal class"),
        ([["Normal"]], [["Normal"]], CLASSES, "line up"),
    ],
)
def test_class_metrics_refuses_bad_input(true, pred, classes, message):
    with pytest.raises(ValueError, match=message):
        class_metrics(true, pred, classes, "Normal")


def test_recall_by_category_by_hand():
    cats = ["Normal", "Normal", "DoS", "DoS", "DoS", "DoS", "Worms"]
    scores = [0.9, 0.1, 0.8, 0.5, 0.49, 0.0, 0.7]
    got = recall_by_category(cats, scores, 0.5, "Normal")
    assert got == {"DoS": 0.5, "Worms": 1.0}  # flagged when score >= threshold


def test_recall_by_category_without_attacks_is_empty():
    assert recall_by_category(["Normal"], [0.3], 0.5, "Normal") == {}


@pytest.mark.parametrize(
    "cats, scores, message",
    [
        (["DoS"], [0.1, 0.2], "line up"),
        ([["DoS"]], [[0.1]], "line up"),
        (["DoS"], [float("nan")], "NaN"),
        (["DoS"], [float("inf")], "NaN"),
    ],
)
def test_recall_by_category_refuses_bad_input(cats, scores, message):
    with pytest.raises(ValueError, match=message):
        recall_by_category(cats, scores, 0.5, "Normal")
