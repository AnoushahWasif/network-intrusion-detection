import json

import numpy as np
import pandas as pd
import pytest
from conftest import flows
from sklearn.dummy import DummyClassifier
from threadpoolctl import threadpool_info

from nids.data import CATEGORY, LABEL, NORMAL, TTL
from nids.features import LeakageError, Splits, columns, split_validation
from nids.multiclass import CLASSES, all_models, compare, main, run, table

# Each planted category sends a different number of bytes; Worms is rare.
LEVELS = {"Normal": 200, "Generic": 2_000, "Exploits": 20_000, "DoS": 200_000, "Worms": 2e6}
SHARE = {"Normal": 0.4, "Generic": 0.25, "Exploits": 0.2, "DoS": 0.12, "Worms": 0.03}


def categorised(n=1000, seed=0):
    df = flows(n, seed)
    rng = np.random.default_rng(seed)
    df[CATEGORY] = rng.choice(list(SHARE), n, p=list(SHARE.values()))
    df[LABEL] = (df[CATEGORY] != NORMAL).astype(int)
    df["sbytes"] = df[CATEGORY].map(LEVELS) * rng.uniform(0.7, 1.4, n)
    df["sttl"] = np.where(df[LABEL] == 1, 254, 31)
    return df


@pytest.fixture(scope="module")
def compared():
    splits = split_validation(categorised())
    return splits, compare(splits)


def test_classes_put_normal_first_then_all_nine_attacks():
    assert CLASSES[0] == NORMAL and len(CLASSES) == len(set(CLASSES)) == 10


@pytest.mark.parametrize("name", ["logistic_regression", "random_forest", "lightgbm"])
@pytest.mark.parametrize("with_ttl", [True, False])
def test_models_learn_the_planted_categories(name, with_ttl):
    fit, valid = categorised(seed=0), categorised(500, seed=1)
    model = all_models(with_ttl)[name].fit(fit[columns(with_ttl)], fit[CATEGORY])
    predicted = model.predict(valid[columns(with_ttl)])
    assert (predicted == valid[CATEGORY]).mean() > 0.9


def test_majority_calls_everything_normal(compared):
    _, rows = compared
    majority = next(r for r in rows if r["model"] == "majority" and r["with_ttl"])
    assert majority["per_class"][NORMAL]["recall"] == 1
    for c in ("Generic", "Exploits", "DoS", "Worms"):
        assert majority["per_class"][c]["recall"] == 0
        assert majority["per_class"][c]["as_normal"] == 1


def test_compare_reports_every_model_and_class_with_and_without_ttl(compared):
    splits, rows = compared
    names = {"majority", "logistic_regression", "random_forest", "lightgbm", "lightgbm_weighted"}
    assert {(r["model"], r["with_ttl"]) for r in rows} == {
        (n, t) for n in names for t in (True, False)
    }
    for r in rows:
        assert list(r["per_class"]) == CLASSES
        assert np.sum(r["confusion"]) == len(splits.valid)


def test_model_without_ttl_ignores_ttl_columns():
    fit, valid = categorised(seed=0), categorised(300, seed=1)
    model = all_models(with_ttl=False)["random_forest"].fit(fit, fit[CATEGORY])
    shuffled = valid.copy()
    for col in TTL:
        shuffled[col] = np.random.default_rng(2).permutation(shuffled[col].to_numpy())
    assert np.array_equal(model.predict(valid), model.predict(shuffled))


def test_category_missing_from_the_fitting_rows_scores_zero_not_a_crash():
    df = categorised()
    worms = df[CATEGORY] == "Worms"
    splits = Splits(df[~worms].iloc[200:], pd.concat([df[~worms].iloc[:200], df[worms]]))
    rows = compare(splits, models_for=lambda t: {"rf": all_models(t)["random_forest"]})
    for r in rows:
        assert r["per_class"]["Worms"]["recall"] == 0
        assert r["per_class"]["Worms"]["support"] == worms.sum()


def test_compare_refuses_leaky_splits():
    df = categorised(100)
    with pytest.raises(LeakageError):
        compare(Splits(df, df.iloc[:20]))


def threads(api):
    return [pool["num_threads"] for pool in threadpool_info() if pool["user_api"] == api]


def test_fits_use_one_blas_thread_and_leave_the_tree_models_threads_alone():
    seen = []

    class Recorder(DummyClassifier):
        def fit(self, X, y):
            seen.append((threads("blas"), threads("openmp")))
            return super().fit(X, y)

    before = threads("blas"), threads("openmp")
    compare(split_validation(categorised()), models_for=lambda t: {"recorder": Recorder()})
    assert len(seen) == 2
    for blas, openmp in seen:
        assert blas and set(blas) == {1}
        assert openmp == before[1]
    assert (threads("blas"), threads("openmp")) == before


def test_run_writes_strict_json_with_null_for_empty_classes(tmp_path):
    out = tmp_path / "reports" / "multiclass.json"
    rows = run(categorised(), out)
    saved = json.loads(out.read_text(), parse_constant=lambda c: pytest.fail(f"non-JSON {c}"))
    assert len(saved) == len(rows) == 10
    shellcode = saved[0]["per_class"]["Shellcode"]  # not in the synthetic data
    assert shellcode["support"] == 0 and shellcode["recall"] is None


def test_table_lists_every_model_and_category(compared):
    text = table(compared[1])
    for c in CLASSES:
        assert c in text
    assert text.count("lightgbm_weighted") == 3  # two summary rows and the per-category header


def test_main_refuses_arguments():
    with pytest.raises(SystemExit, match="usage"):
        main(["--fast"])
