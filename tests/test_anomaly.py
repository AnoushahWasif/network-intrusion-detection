import json

import numpy as np
import pytest
from conftest import flows
from sklearn.metrics import roc_auc_score

from nids.anomaly import (
    Autoencoder,
    anomaly_scores,
    compare,
    detectors,
    main,
    run,
    table,
)
from nids.data import CATEGORY, LABEL, NORMAL, TTL
from nids.features import LeakageError, Splits, columns, split_validation

SHARE = {"Normal": 0.6, "DoS": 0.2, "Generic": 0.2}
VOLUME = ["sbytes", "dbytes", "spkts", "dpkts", "rate", "sload", "dload", "smean"]


def planted(n=800, seed=0):
    """DoS flows are floods: far more bytes, packets, rate and load than normal ones. Generic
    flows are drawn exactly like normal ones, so nothing without labels can tell them apart."""
    df = flows(n, seed)
    rng = np.random.default_rng(seed)
    df[CATEGORY] = rng.choice(list(SHARE), n, p=list(SHARE.values()))
    df[LABEL] = (df[CATEGORY] != NORMAL).astype(int)
    flood = df[CATEGORY] == "DoS"
    for col in VOLUME:
        df[col] = np.where(flood, 500_000, 300) * rng.uniform(0.8, 1.2, n)
    df["sttl"] = 62
    return df


@pytest.fixture(scope="module")
def compared():
    splits = split_validation(planted())
    return splits, compare(splits)


def fitted_scores(name, with_ttl):
    fit, valid = planted(seed=0), planted(400, seed=1)
    normal = fit[fit[LABEL] == 0]
    model = detectors(with_ttl)[name].fit(normal[columns(with_ttl)])
    return valid, anomaly_scores(model, valid[columns(with_ttl)])


def ranks_above_normal(valid, scores, category):
    """Share of (category, normal) pairs where the category flow scores higher (ROC-AUC)."""
    keep = valid[CATEGORY].isin([category, NORMAL]).to_numpy()
    return roc_auc_score(valid[CATEGORY][keep] == category, scores[keep])


@pytest.mark.parametrize("with_ttl", [True, False])
def test_autoencoder_flags_the_unusual_category_not_the_lookalike(with_ttl):
    valid, scores = fitted_scores("autoencoder", with_ttl)
    cut = np.quantile(scores[valid[LABEL] == 0], 0.99)
    assert (scores[valid[CATEGORY] == "DoS"] > cut).mean() > 0.95
    assert (scores[valid[CATEGORY] == "Generic"] > cut).mean() < 0.1


@pytest.mark.parametrize("with_ttl", [True, False])
def test_isolation_forest_ranks_the_unusual_category_higher_but_not_past_the_edge(with_ttl):
    """Splits are drawn inside the normal rows' range, so a flood far beyond it is isolated no
    faster than the most extreme normal flow: it ranks higher on average, but most of it isn't
    above the 1% cut when most columns are noise."""
    valid, scores = fitted_scores("isolation_forest", with_ttl)
    assert ranks_above_normal(valid, scores, "DoS") > 0.75
    assert ranks_above_normal(valid, scores, "Generic") < 0.65


def test_attack_rows_in_the_fitting_set_change_nothing():
    splits = split_validation(planted())
    no_dos = splits.fit[splits.fit[CATEGORY] != "DoS"]
    one = compare(splits, supervised_for=_skip)
    two = compare(Splits(no_dos, splits.valid), supervised_for=_skip)
    for a, b in zip(one, two, strict=True):
        assert a["threshold"] == b["threshold"] and a["recall"] == b["recall"]


class _Constant:
    """Stands in for the supervised model where only the detectors matter."""

    def fit(self, X, y):
        return self

    def predict_proba(self, X):
        return np.tile([0.5, 0.5], (len(X), 1))


def _skip(with_ttl):
    return _Constant()


def test_compare_reports_detectors_and_supervised_at_one_percent(compared):
    splits, rows = compared
    names = {"isolation_forest", "autoencoder", "lightgbm_supervised"}
    assert {(r["model"], r["with_ttl"]) for r in rows} == {
        (n, t) for n in names for t in (True, False)
    }
    for r in rows:
        assert r["fpr"] <= 0.01
        assert r["recall_low"] <= r["recall"] <= r["recall_high"]
        assert set(r["recall_by_category"]) == {"DoS", "Generic"}


def test_supervised_finds_both_detectors_miss_the_lookalike(compared):
    _, rows = compared
    by = {(r["model"], r["with_ttl"]): r["recall_by_category"] for r in rows}
    assert by[("lightgbm_supervised", True)]["DoS"] > 0.95
    assert by[("autoencoder", True)]["DoS"] > 0.95
    for name in ("isolation_forest", "autoencoder"):
        assert by[(name, True)]["Generic"] < 0.1


def test_detector_without_ttl_ignores_ttl_columns():
    fit, valid = planted(seed=0), planted(300, seed=1)
    model = detectors(with_ttl=False)["isolation_forest"].fit(fit[fit[LABEL] == 0])
    shuffled = valid.copy()
    for col in TTL:
        shuffled[col] = np.random.default_rng(2).permutation(shuffled[col].to_numpy())
    assert np.array_equal(anomaly_scores(model, valid), anomaly_scores(model, shuffled))


def test_autoencoder_scores_far_off_rows_as_less_normal():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(500, 6))
    model = Autoencoder(hidden=(4,), max_iter=300).fit(X)
    scores = model.score_samples(np.vstack([X[:5], X[:5] * 20]))
    assert scores.shape == (10,) and (scores[5:] < scores[:5].min()).all()


def test_autoencoder_is_repeatable():
    X = np.random.default_rng(1).normal(size=(200, 4))
    a = Autoencoder(hidden=(3,), max_iter=50).fit(X).score_samples(X)
    b = Autoencoder(hidden=(3,), max_iter=50).fit(X).score_samples(X)
    assert np.array_equal(a, b)


def test_compare_refuses_leaky_splits():
    df = planted(100)
    with pytest.raises(LeakageError):
        compare(Splits(df, df.iloc[:20]))


def test_run_writes_strict_json(tmp_path):
    out = tmp_path / "reports" / "anomaly.json"
    rows = run(planted(400), out)
    saved = json.loads(out.read_text(), parse_constant=lambda c: pytest.fail(f"non-JSON {c}"))
    assert len(saved) == len(rows) == 6
    assert all("recall_by_category" in r for r in saved)


def test_table_lists_every_model_and_category(compared):
    text = table(compared[1])
    assert "DoS" in text and "Generic" in text
    assert text.count("lightgbm_supervised") == 3  # two summary rows and the category header


def test_main_refuses_arguments():
    with pytest.raises(SystemExit, match="usage"):
        main(["--fast"])
