import numpy as np
import pytest
from conftest import flows

from nids.data import LABEL, TTL
from nids.evaluate import binary_metrics, threshold_at_fpr
from nids.features import columns
from nids.models import TtlRule, attack_scores, baselines, lightgbm


def labelled(n=600, seed=0):
    """Synthetic flows where attacks have a high source TTL and send more bytes."""
    df = flows(n, seed)
    rng = np.random.default_rng(seed)
    attack = df[LABEL] == 1
    df["sttl"] = np.where(attack, 254, 31) + rng.integers(0, 2, n)
    df["sbytes"] = np.where(attack, 5000, 200) * rng.uniform(0.5, 1.5, n)
    return df


def test_majority_catches_nothing_at_one_percent():
    df = labelled()
    model = baselines()["majority"].fit(df[columns()], df[LABEL])
    scores = attack_scores(model, df[columns()])
    m = binary_metrics(df[LABEL], scores, threshold_at_fpr(df[LABEL], scores))
    assert m["tp"] == 0 and m["fp"] == 0


def test_ttl_rule_scores_ttl_only_and_learns_nothing():
    df = labelled()
    rule = TtlRule().fit(df[columns()], df[LABEL])
    scores = attack_scores(rule, df)
    assert np.allclose(scores, df["sttl"] / 255)
    m = binary_metrics(df[LABEL], scores, threshold_at_fpr(df[LABEL], scores))
    assert m["recall"] == 1.0 and m["fp"] == 0


def test_ttl_rule_clips_out_of_range_values():
    df = labelled(12)
    df.loc[0, "sttl"] = 300
    scores = attack_scores(TtlRule(), df)
    assert scores.max() == 1.0 and scores.min() >= 0


def test_no_ttl_rule_without_ttl():
    assert "ttl_rule" not in baselines(with_ttl=False)
    assert set(baselines()) == {"majority", "logistic_regression", "ttl_rule"}


@pytest.mark.parametrize("with_ttl", [True, False])
def test_logistic_regression_learns_the_planted_signal(with_ttl):
    fit, valid = labelled(seed=0), labelled(seed=1)
    model = baselines(with_ttl)["logistic_regression"].fit(fit[columns(with_ttl)], fit[LABEL])
    scores = attack_scores(model, valid[columns(with_ttl)])
    assert ((scores >= 0) & (scores <= 1)).all()
    m = binary_metrics(valid[LABEL], scores, threshold_at_fpr(valid[LABEL], scores))
    assert m["recall"] > 0.9


def test_model_without_ttl_ignores_ttl_columns():
    fit, valid = labelled(seed=0), labelled(seed=1)
    model = baselines(with_ttl=False)["logistic_regression"].fit(fit, fit[LABEL])
    shuffled = valid.copy()
    for col in TTL:
        shuffled[col] = np.random.default_rng(2).permutation(shuffled[col].to_numpy())
    assert np.array_equal(attack_scores(model, valid), attack_scores(model, shuffled))


def test_unseen_category_at_scoring_time_is_fine():
    fit, valid = labelled(seed=0), labelled(60, seed=1)
    valid.loc[valid.index[:5], "proto"] = "sctp"  # never in the fitting rows
    model = baselines()["logistic_regression"].fit(fit[columns()], fit[LABEL])
    assert len(attack_scores(model, valid[columns()])) == 60


@pytest.mark.parametrize("name", ["random_forest", "lightgbm"])
@pytest.mark.parametrize("with_ttl", [True, False])
def test_tree_models_learn_the_planted_signal(name, with_ttl):
    from nids.models import all_models

    fit, valid = labelled(seed=0), labelled(seed=1)
    model = all_models(with_ttl)[name].fit(fit[columns(with_ttl)], fit[LABEL])
    scores = attack_scores(model, valid[columns(with_ttl)])
    m = binary_metrics(valid[LABEL], scores, threshold_at_fpr(valid[LABEL], scores))
    assert m["recall"] > 0.9


def test_compare_reports_every_model_with_and_without_ttl():
    from nids.features import split_validation
    from nids.models import compare

    rows = compare(split_validation(labelled(400)))
    got = {(r["model"], r["with_ttl"]) for r in rows}
    names = {"majority", "logistic_regression", "random_forest", "lightgbm"}
    assert got == {(n, t) for n in names for t in (True, False)} | {("ttl_rule", True)}
    for r in rows:
        assert r["fpr"] <= 0.01 and r["recall_low"] <= r["recall"] <= r["recall_high"]


def test_compare_refuses_leaky_splits():
    from nids.features import LeakageError, Splits
    from nids.models import compare

    df = labelled(100)
    with pytest.raises(LeakageError):
        compare(Splits(df, df.iloc[:20]))


def test_run_writes_strict_json(tmp_path):
    import json

    from nids.models import run

    out = tmp_path / "reports" / "binary.json"
    rows = run(labelled(400), out)
    saved = json.loads(out.read_text(), parse_constant=lambda c: pytest.fail(f"non-JSON {c}"))
    assert len(saved) == len(rows) == 9
    majority = next(r for r in saved if r["model"] == "majority" and r["with_ttl"])
    assert majority["tp"] == 0 and majority["precision"] is None  # NaN written as null


def test_lightgbm_is_unweighted_unless_asked():
    assert lightgbm()["model"].class_weight is None
    assert lightgbm(class_weight="balanced")["model"].class_weight == "balanced"
