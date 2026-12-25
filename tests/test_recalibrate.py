import json

import numpy as np
import pandas as pd
import pytest
from conftest import flows
from test_final import held_out, small_lightgbm
from test_replay import labelled

from nids.data import ID, LABEL
from nids.features import columns
from nids.recalibrate import main, run, sample_threshold, split_copies, study, table


def drifted(n=4000, seed=0):
    """Normal scores sit higher than when the threshold (0.99) was chosen: 5% are now over it."""
    test = flows(n, seed)
    rng = np.random.default_rng(seed)
    scores = np.where(test[LABEL] == 1, 1.5 + rng.random(n), rng.random(n) * 0.99 / 0.95)
    return test, scores


def test_a_clean_sample_brings_the_false_alarm_rate_back():
    test, scores = drifted()
    before, after = study(test, scores, 0.99, settings=[(800, 0.0)], splits=3, draws=10)
    assert before["sample"] == 0 and before["fpr"]["median"] > 0.035
    assert 0.003 < after["fpr"]["median"] < 0.018
    assert after["recall"]["median"] == 1  # attacks score well above every normal flow here


def test_bigger_samples_spread_less():
    test, scores = drifted()
    _, small, big = study(test, scores, 0.99, settings=[(100, 0.0), (900, 0.0)], splits=3)
    assert big["fpr"]["p95"] - big["fpr"]["p5"] < small["fpr"]["p95"] - small["fpr"]["p5"]


def test_attacks_in_the_sample_raise_the_threshold_and_cost_recall():
    test, scores = drifted()
    _, clean, dirty = study(test, scores, 0.99, settings=[(800, 0.0), (800, 0.05)], splits=3)
    assert dirty["recall"]["median"] < clean["recall"]["median"]
    assert dirty["fpr"]["median"] <= clean["fpr"]["median"]


def test_the_sample_holds_the_stated_number_of_attacks():
    # 100 flows allow one false positive. With two attacks in it, the cut lands above the second.
    normal, attacks = np.zeros(500), np.ones(500)
    rng = np.random.default_rng(0)
    assert sample_threshold(rng, normal, attacks, 100, 0.01) < 1
    assert sample_threshold(rng, normal, attacks, 100, 0.02) > 1


def test_refuses_a_sample_larger_than_the_pool():
    with pytest.raises(ValueError, match="can't draw 50 normal"):
        sample_threshold(np.random.default_rng(0), np.zeros(10), np.ones(10), 50)
    with pytest.raises(ValueError, match="25 attack"):
        sample_threshold(np.random.default_rng(0), np.zeros(50), np.ones(10), 50, 0.5)


def test_copies_of_a_flow_stay_on_one_side():
    once = flows(300)
    twice = pd.concat([once, once.assign(**{ID: once[ID] + 300})], ignore_index=True)
    in_pool = split_copies(twice, np.random.default_rng(0))
    assert (in_pool[:300] == in_pool[300:]).all()
    assert 0.35 < in_pool.mean() < 0.65


def test_same_seed_same_result():
    test, scores = drifted(1500)
    options = {"settings": [(100, 0.0)], "splits": 2, "draws": 3}
    assert study(test, scores, 0.99, **options) == study(test, scores, 0.99, **options)


def test_model_and_old_threshold_never_see_the_test_file(tmp_path):
    fitted = []

    def recorder(with_ttl):
        model = small_lightgbm(with_ttl)
        fit = model.fit

        def spy(X, y):
            fitted.append((list(X.columns), len(X)))
            return fit(X, y)

        model.fit = spy
        return model

    train = labelled()
    out = tmp_path / "reports" / "r.json"
    rows = run(train, held_out(), out, recorder, settings=[(50, 0.0)], splits=2, draws=2)
    assert len(fitted) == 1
    assert fitted[0][0] == columns(with_ttl=False) and fitted[0][1] < len(train)
    assert json.loads(out.read_text()) == rows
    assert "none" in table(rows)


def test_main_refuses_arguments():
    with pytest.raises(SystemExit, match="usage"):
        main(["--fast"])
