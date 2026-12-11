import json

import numpy as np
import pytest
from conftest import flows

from nids.data import CATEGORY, LABEL, NORMAL
from nids.features import LeakageError, Splits, split_validation
from nids.models import lightgbm
from nids.unseen import compare, main, run, table

SHARE = {"Normal": 0.5, "DoS": 0.15, "Exploits": 0.15, "Worms": 0.2}
VOLUME = ["sbytes", "spkts", "rate", "sload"]


def planted(n=1200, seed=0):
    """DoS and Exploits are both floods, so a model that learned one catches the other. Worms
    have their own signature (very long flows) that no other category shares."""
    df = flows(n, seed)
    rng = np.random.default_rng(seed)
    df[CATEGORY] = rng.choice(list(SHARE), n, p=list(SHARE.values()))
    df[LABEL] = (df[CATEGORY] != NORMAL).astype(int)
    flood = df[CATEGORY].isin(["DoS", "Exploits"])
    for col in VOLUME:
        df[col] = np.where(flood, 500_000, 300) * rng.uniform(0.8, 1.2, n)
    df["dur"] = np.where(df[CATEGORY] == "Worms", 1000, 1) * rng.uniform(0.5, 1.5, n)
    return df


@pytest.fixture(scope="module")
def compared():
    splits = split_validation(planted())
    return splits, compare(splits)


def by(rows, category, with_ttl=True):
    return next(r for r in rows if r["category"] == category and r["with_ttl"] == with_ttl)


def test_every_attack_category_with_and_without_ttl(compared):
    _, rows = compared
    assert {(r["category"], r["with_ttl"]) for r in rows} == {
        (c, t) for c in ("DoS", "Exploits", "Worms") for t in (True, False)
    }
    for r in rows:
        assert r["recall_unseen_low"] <= r["recall_unseen"] <= r["recall_unseen_high"]


def test_held_out_rows_are_dropped_from_fitting(compared):
    splits, rows = compared
    for r in rows:
        assert r["dropped_fitting_rows"] == (splits.fit[CATEGORY] == r["category"]).sum() > 0
        assert r["validation_rows"] == (splits.valid[CATEGORY] == r["category"]).sum()


def test_held_out_model_never_gets_the_category():
    splits = split_validation(planted())
    fitted_on = []

    def spy(with_ttl):
        model = lightgbm(with_ttl)
        fit = model.fit

        def record(X, y):
            fitted_on.append(set(splits.fit.loc[X.index, CATEGORY]))
            return fit(X, y)

        model.fit = record
        return model

    compare(splits, model_for=spy, categories=["Worms"])
    # per TTL setting: the full model, then the one without Worms
    assert [("Worms" in s) for s in fitted_on] == [True, False, True, False]


def test_lookalike_attack_is_still_caught_when_unseen(compared):
    _, rows = compared
    assert by(rows, "DoS")["recall_seen"] > 0.95
    assert by(rows, "DoS")["recall_unseen"] > 0.95  # learned from Exploits


@pytest.mark.parametrize("seed", [0, 3])
def test_attack_with_its_own_signature_is_only_caught_by_chance_when_unseen(seed):
    """Unseen Worms land in whichever edge leaf the trees happened to grow on `dur`: over 4 seeds
    their recall ran from 0.02 to 0.69, against 1.0 every time when seen."""
    rows = compare(split_validation(planted(seed=seed)), categories=["Worms"])
    for worms in rows:
        assert worms["recall_seen"] > 0.95
        assert worms["recall_unseen"] < 0.8


@pytest.mark.parametrize("bad", [["Normal"], ["Shellcode"], ["dos"]])
def test_refuses_normal_or_absent_categories(bad):
    splits = split_validation(planted(300))
    with pytest.raises(ValueError, match="not an attack category"):
        compare(splits, categories=bad)


def test_compare_refuses_leaky_splits():
    df = planted(100)
    with pytest.raises(LeakageError):
        compare(Splits(df, df.iloc[:20]), categories=["DoS"])


def test_run_writes_strict_json(tmp_path):
    out = tmp_path / "reports" / "unseen.json"
    rows = run(planted(400), out)
    saved = json.loads(out.read_text(), parse_constant=lambda c: pytest.fail(f"non-JSON {c}"))
    assert len(saved) == len(rows) == 6


def test_table_lists_every_category(compared):
    text = table(compared[1])
    assert all(c in text for c in ("DoS", "Exploits", "Worms"))


def test_main_refuses_arguments():
    with pytest.raises(SystemExit, match="usage"):
        main(["--fast"])
