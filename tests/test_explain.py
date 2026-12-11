import numpy as np
import pandas as pd
import pytest
from conftest import flows

from nids.data import CATEGORICAL, LABEL, TTL
from nids.explain import MAX_VALUE_TEXT, contributions, explain, reasons, value_text
from nids.features import columns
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
