import json

import numpy as np
import pandas as pd
import pytest
from conftest import flows

from nids.data import CATEGORICAL, LABEL, TTL
from nids.explain import (
    MAX_VALUE_TEXT,
    alert_reasons,
    contributions,
    explain,
    importance,
    main,
    reasons,
    run,
    summarise,
    table,
    top_reason_shares,
    value_text,
)
from nids.features import LeakageError, Splits, columns, split_validation
from nids.models import lightgbm, logistic_regression


def labelled(n=600, seed=0):
    """Attacks send far more bytes over udp; everything else is noise."""
    df = flows(n, seed)
    rng = np.random.default_rng(seed)
    attack = df[LABEL] == 1
    df["sbytes"] = np.where(attack, 50_000, 300) * rng.uniform(0.8, 1.2, n)
    df["proto"] = np.where(attack, "udp", "tcp")
    return df


@pytest.fixture(scope="module")
def fitted():
    df = labelled()
    return lightgbm().fit(df[columns()], df[LABEL]), labelled(200, seed=1)


def test_contributions_add_up_to_the_raw_score(fitted):
    model, valid = fitted
    contrib, base = contributions(model, valid[columns()])
    raw = model[-1].predict(model[:-1].transform(valid[columns()]), raw_score=True)
    assert np.allclose(contrib.sum(axis=1) + base, raw)


def test_one_hot_columns_are_summed_back_to_their_source(fitted):
    model, valid = fitted
    contrib, _ = contributions(model, valid[columns()])
    assert set(contrib.columns) == set(columns())
    assert not [c for c in contrib.columns if c.startswith(tuple(f"{c}_" for c in CATEGORICAL))]
    assert contrib.index.equals(valid.index)


def test_planted_signal_tops_the_reasons_for_attacks(fitted):
    model, valid = fitted
    attacks = valid[valid[LABEL] == 1].head(20)
    for flow_reasons in explain(model, attacks[columns()]):
        assert flow_reasons[0]["feature"] in {"sbytes", "proto"}
        pushes = [r["push"] for r in flow_reasons]
        assert pushes == sorted(pushes, reverse=True) and all(p > 0 for p in pushes)


def test_reasons_show_the_flow_value_and_push():
    contrib = pd.Series({"sbytes": 2.5, "proto": 0.7, "dur": -1.0, "sttl": 0.0})
    flow = pd.Series({"sbytes": 48213.7, "proto": "udp", "dur": 0.1, "sttl": 254})
    got = reasons(contrib, flow, top=5)
    assert [r["text"] for r in got] == ["sbytes = 4.821e+04 (+2.50)", "proto = udp (+0.70)"]


def test_a_flow_pushed_only_towards_normal_has_no_reasons():
    contrib = pd.Series({"sbytes": -0.4, "dur": 0.0})
    assert reasons(contrib, pd.Series({"sbytes": 1, "dur": 2})) == []


def test_ties_keep_column_order():
    contrib = pd.Series({"a": 1.0, "b": 1.0, "c": 1.0})
    flow = pd.Series({"a": 1, "b": 2, "c": 3})
    assert [r["feature"] for r in reasons(contrib, flow, top=2)] == ["a", "b"]


def test_top_must_be_positive():
    with pytest.raises(ValueError, match="at least 1"):
        reasons(pd.Series({"a": 1.0}), pd.Series({"a": 1}), top=0)


def test_unseen_proto_value_is_explained_not_refused(fitted):
    model, valid = fitted
    odd = valid[columns()].head(3).copy()
    odd["proto"] = "sctp"
    assert len(explain(model, odd)) == 3


def test_duplicate_index_labels_are_fine(fitted):
    model, valid = fitted
    twice = pd.concat([valid[columns()].head(2)] * 2)
    assert len(explain(model, twice)) == 4


def test_without_ttl_model_never_gives_a_ttl_reason():
    df = labelled()
    model = lightgbm(with_ttl=False).fit(df[columns(False)], df[LABEL])
    contrib, _ = contributions(model, df[columns()])  # extra TTL columns are ignored
    assert not set(TTL) & set(contrib.columns)


@pytest.mark.parametrize(
    "value, text",
    [
        (254, "254"),
        (np.int64(7), "7"),
        (0.000123456, "0.0001235"),
        (float("nan"), "n/a"),
        (float("inf"), "n/a"),
        (True, "True"),
        ("udp", "udp"),
        ("ud‮p", "udp"),  # right-to-left override would reorder the dashboard text
        ("a\nb\x1b[31mc", "ab[31mc"),
        ("x" * 100, "x" * (MAX_VALUE_TEXT - 1) + "…"),
    ],
)
def test_value_text_is_short_and_printable(value, text):
    assert value_text(value) == text


def test_refuses_other_models():
    df = labelled(100)
    lr = logistic_regression().fit(df[columns()], df[LABEL])
    with pytest.raises(TypeError, match="LGBMClassifier"):
        contributions(lr, df[columns()])


def test_refuses_an_unfitted_model():
    with pytest.raises(ValueError, match="fitted"):
        contributions(lightgbm(), labelled(10)[columns()])


def test_refuses_a_multiclass_model():
    df = labelled()
    model = lightgbm().fit(df[columns()], df["attack_cat"])
    with pytest.raises(ValueError, match="binary"):
        contributions(model, df[columns()])


def test_importance_is_mean_absolute_value_largest_first():
    contrib = pd.DataFrame({"a": [1.0, -1.0], "b": [-3.0, 1.0], "c": [0.0, 0.0]})
    assert list(importance(contrib).items()) == [("b", 2.0), ("a", 1.0), ("c", 0.0)]


def test_top_reason_shares_by_hand():
    contrib = pd.DataFrame({"a": [3.0, 0.1, 2.0, 0.0], "b": [1.0, 0.5, 0.2, 0.3]})
    assert top_reason_shares(contrib) == {"a": 0.5, "b": 0.5}
    assert top_reason_shares(contrib, n=1) in ({"a": 0.5}, {"b": 0.5})
    assert top_reason_shares(contrib.iloc[[]]) == {}


@pytest.fixture(scope="module")
def summarised():
    return summarise(split_validation(labelled(800)))


def test_summary_per_ttl_setting(summarised):
    assert [r["with_ttl"] for r in summarised] == [True, False]
    for r in summarised:
        assert set(r["importance"]) == set(columns(r["with_ttl"]))
        assert r["alerts"] > 0 and r["false_alarms"] <= r["alerts"]


def test_no_ttl_column_appears_anywhere_without_ttl(summarised):
    without = summarised[1]
    named = set(without["importance"]) | set(without["top_reason_false_alarms"])
    for shares in without["top_reason_by_category"].values():
        named |= set(shares)
    for alerts in without["example_alerts"].values():
        named |= {r["feature"] for r in alerts}
    assert not named & set(TTL)


def test_planted_signal_is_the_top_reason_for_every_category(summarised):
    for r in summarised:
        assert list(r["importance"])[0] in {"sbytes", "proto"}
        for c, shares in r["top_reason_by_category"].items():
            assert set(shares) <= {"sbytes", "proto"}, c
            assert sum(shares.values()) == pytest.approx(1)
        for alerts in r["example_alerts"].values():
            assert 1 <= len(alerts) <= 3


def test_alert_reasons_by_hand():
    contrib = pd.DataFrame(
        {"sbytes": [2.0, 0.1, 1.5, 0.0, 0.2], "proto": [0.5, 0.9, 0.1, 0.0, 0.1]}
    )
    flows_ = pd.DataFrame({"sbytes": [9e4, 10, 7e4, 5, 20], "proto": ["udp"] * 5})
    category = np.array(["DoS", "DoS", "DoS", "Worms", "Normal"])
    flagged = np.array([True, True, False, False, True])
    got = alert_reasons(contrib, flows_, category, flagged)
    assert got["top_reason_by_category"] == {"DoS": {"sbytes": 0.5, "proto": 0.5}, "Worms": {}}
    assert got["top_reason_false_alarms"] == {"sbytes": 1.0}
    assert list(got["example_alerts"]) == ["DoS"]  # Worms had no alert, so no example
    assert got["example_alerts"]["DoS"][0]["text"] == "sbytes = 9e+04 (+2.00)"


def test_summary_refuses_leaky_splits():
    df = labelled(100)
    with pytest.raises(LeakageError):
        summarise(Splits(df, df.iloc[:20]))


def test_run_writes_strict_json_and_table_reads(tmp_path):
    out = tmp_path / "reports" / "shap.json"
    rows = run(labelled(400), out)
    saved = json.loads(out.read_text(), parse_constant=lambda c: pytest.fail(f"non-JSON {c}"))
    assert len(saved) == 2 and saved[0]["example_alerts"]
    text = table(rows)
    assert "mean |SHAP|, with TTL" in text and "false alarms" in text


def test_main_refuses_arguments():
    with pytest.raises(SystemExit, match="usage"):
        main(["--fast"])
