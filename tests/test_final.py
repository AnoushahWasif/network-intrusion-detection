import json

import pandas as pd
import pytest
from test_replay import labelled

from nids.data import CATEGORY, ID, LABEL
from nids.evaluate import threshold_at_fpr
from nids.features import columns, split_validation
from nids.final import main, repeats_train, score_once, table
from nids.models import attack_scores, lightgbm


def small_lightgbm(with_ttl=True, class_weight=None):
    model = lightgbm(with_ttl, class_weight)
    model.set_params(model__n_estimators=30)
    return model


def weighted(with_ttl=True):
    return small_lightgbm(with_ttl, "balanced")


def held_out(n=400, seed=7):
    """A test file numbered from 1 again, as the official one is."""
    return labelled(n, seed)


def scored(tmp_path, train=None, test=None, **kwargs):
    return score_once(
        labelled() if train is None else train,
        held_out() if test is None else test,
        out=tmp_path / "test_results.json",
        binary_for=kwargs.get("binary_for", small_lightgbm),
        categories_for=weighted,
    )


@pytest.fixture(scope="module")
def result(tmp_path_factory):
    return scored(tmp_path_factory.mktemp("final"))


def test_report_has_both_tasks_and_both_ttl_settings(result):
    assert [r["with_ttl"] for r in result["binary"]] == [True, False]
    assert [r["with_ttl"] for r in result["multiclass"]] == [True, False]
    assert result["test_rows"] == 400


def test_planted_signal_carries_over_to_test(result):
    for r in result["binary"]:
        assert r["test"]["recall"] > 0.95
    for r in result["multiclass"]:
        assert r["test"]["accuracy"] > 0.3  # attack kinds share one signal: only binary is easy


def test_test_fpr_is_measured_not_assumed(result):
    for r in result["binary"]:
        t = r["test"]
        assert t["fpr"] == t["fp"] / (t["fp"] + t["tn"])


def test_threshold_comes_from_validation_and_test_fpr_can_exceed_it(tmp_path):
    """Normal test flows that look like attacks: a threshold from validation flags them, so the
    test FPR goes past 1%. One picked on test would quietly hide them."""
    train, test = labelled(), held_out()
    normal = test.index[test[LABEL] == 0][:20]
    test.loc[normal, "sbytes"] = 50_000
    test.loc[normal, "proto"] = "udp"
    result = scored(tmp_path, train, test)
    splits = split_validation(train)
    cols = columns(False)
    model = small_lightgbm(False).fit(splits.fit[cols], splits.fit[LABEL])
    expected = threshold_at_fpr(splits.valid[LABEL], attack_scores(model, splits.valid[cols]))
    assert result["binary"][1]["threshold"] == expected
    assert result["binary"][1]["test"]["fpr"] > 0.05


def test_no_model_is_fitted_on_test_rows(tmp_path):
    test = held_out().assign(**{ID: lambda d: d[ID] + 10_000_000})
    seen = []

    def spy(with_ttl=True, class_weight=None):
        model = small_lightgbm(with_ttl, class_weight)
        fit = model.fit

        def recording(X, y):
            seen.append(set(X.index))
            return fit(X, y)

        model.fit = recording
        return model

    scored(tmp_path, test=test.set_index(test[ID]), binary_for=spy)
    assert seen and all(not (s & set(test[ID])) for s in seen)


def test_refuses_to_score_twice_and_keeps_the_first_result(tmp_path):
    first = scored(tmp_path)
    before = (tmp_path / "test_results.json").read_text()
    with pytest.raises(FileExistsError, match="has been scored"):
        scored(tmp_path)
    assert (tmp_path / "test_results.json").read_text() == before
    assert json.loads(before)["test_rows"] == first["test_rows"]


def test_report_is_strict_json(tmp_path):
    scored(tmp_path)
    text = (tmp_path / "test_results.json").read_text()
    assert "NaN" not in text and "Infinity" not in text
    json.loads(text)


def test_repeats_match_features_and_category_not_id():
    train = labelled(50)
    test = train.head(5).copy()
    test[ID] = test[ID] + 1000
    other_category = train.iloc[[5]].assign(**{CATEGORY: "Backdoor", LABEL: 1})  # row 5 is Worms
    changed = train.iloc[[6]].assign(sbytes=train["sbytes"].iloc[6] + 1)
    mask = repeats_train(train, pd.concat([test, other_category, changed]))
    assert mask.tolist() == [True] * 5 + [False, False]


def test_new_row_numbers_leave_out_the_repeats(tmp_path):
    train = labelled()
    test = held_out()
    copies = train.tail(30)
    result = scored(tmp_path, train, pd.concat([test, copies], ignore_index=True))
    assert result["test_rows_repeating_train"] >= 30
    for r in result["binary"]:
        assert r["test_new_rows"]["rows"] == 430 - result["test_rows_repeating_train"]


def test_a_test_file_that_only_repeats_train_still_writes_a_report(tmp_path):
    train = labelled()
    result = scored(tmp_path, train, train.tail(200))
    assert result["test_rows_repeating_train"] == 200
    for r in result["binary"]:
        assert r["test_new_rows"]["rows"] == 0
    assert "n/a" in table(result)


def test_unseen_protocol_in_test_is_scored(tmp_path):
    test = held_out()
    test.loc[test.index[:10], "proto"] = "never-seen"
    result = scored(tmp_path, test=test)
    assert result["binary"][0]["test"]["rows"] == 400


def test_table_shows_both_settings(result):
    text = table(result)
    assert "valid rec" in text and "macro_f1" in text
    assert text.count("yes") == 2 and text.count(" no ") >= 2


def test_main_refuses_arguments():
    with pytest.raises(SystemExit, match="usage"):
        main(["--again"])


def test_a_test_file_with_only_attacks_reports_sizes_not_rates(tmp_path):
    train = labelled()
    attacks = held_out()
    result = scored(tmp_path, train, attacks[attacks[LABEL] == 1])
    for r in result["binary"]:
        assert set(r["test"]) == {"rows"}
    assert "n/a" in table(result)
