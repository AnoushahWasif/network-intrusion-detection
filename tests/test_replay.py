import numpy as np
import pandas as pd
import pytest
from conftest import flows

from nids.data import CATEGORY, ID, LABEL, NORMAL, TTL
from nids.features import LeakageError
from nids.replay import (
    CAUGHT,
    FALSE_ALARM,
    MAX_BATCH,
    MISSED,
    PASSED,
    SCORED,
    Detector,
    batch,
    build,
    replay_order,
    score,
    tally,
)


def labelled(n=1000, seed=0):
    """Attacks send far more bytes over udp; everything else is noise."""
    df = flows(n, seed)
    rng = np.random.default_rng(seed)
    attack = df[LABEL] == 1
    df["sbytes"] = np.where(attack, 50_000, 300) * rng.uniform(0.8, 1.2, n)
    df["proto"] = np.where(attack, "udp", "tcp")
    return df


@pytest.fixture(scope="module")
def built():
    return build(labelled())


def test_build_fits_without_ttl_by_default(built):
    detector, _ = built
    assert not detector.with_ttl
    assert not set(TTL) & set(detector.columns)
    assert 0 < detector.threshold <= 1


def test_replay_is_the_validation_flows_never_the_fitting_rows(built):
    _, replay = built
    df = labelled()
    assert 0.15 < len(replay) / len(df) < 0.25
    assert replay[ID].is_unique
    assert set(replay[ID]) < set(df[ID])


def test_replay_order_is_shuffled_and_the_same_every_time():
    df = labelled(200)
    first, second = replay_order(df), replay_order(df)
    assert first[ID].tolist() == second[ID].tolist()
    assert first[ID].tolist() != df[ID].tolist()
    assert sorted(first[ID]) == sorted(df[ID])
    assert replay_order(df, seed=1)[ID].tolist() != first[ID].tolist()


def test_build_refuses_a_train_file_with_leaked_label_column():
    df = labelled()
    with pytest.raises(LeakageError):
        build(df.assign(id=1))


def test_batches_walk_the_replay_and_end_empty(built):
    _, replay = built
    seen, position = [], 0
    while len(chunk := batch(replay, position, 64)):
        seen += chunk[ID].tolist()
        position += len(chunk)
    assert seen == replay[ID].tolist()
    assert batch(replay, len(replay) + 10, 5).empty


@pytest.mark.parametrize("size", [0, -1, MAX_BATCH + 1])
def test_batch_size_out_of_range_is_refused(built, size):
    with pytest.raises(ValueError, match="batch size"):
        batch(built[1], 0, size)


def test_negative_position_is_refused(built):
    with pytest.raises(ValueError, match="negative"):
        batch(built[1], -1, 10)


def test_score_marks_alerts_at_the_threshold(built):
    detector, replay = built
    scored = score(detector, replay)
    assert list(scored.columns) == SCORED
    assert (scored["alert"] == (scored["score"] >= detector.threshold)).all()
    assert scored[ID].tolist() == replay[ID].tolist()


def test_planted_attacks_are_caught_with_the_planted_reason(built):
    detector, replay = built
    scored = score(detector, replay)
    attacks = scored[scored[CATEGORY] != NORMAL]
    assert (attacks["outcome"] == CAUGHT).mean() > 0.95
    assert attacks.loc[attacks["alert"], "reasons"].str.contains("sbytes|proto").all()


def test_reasons_only_on_alerts(built):
    detector, replay = built
    scored = score(detector, replay)
    assert (scored.loc[~scored["alert"], "reasons"] == "").all()
    assert (scored.loc[scored["alert"], "reasons"] != "").all()


def test_outcomes_follow_alert_and_label(built):
    detector, replay = built
    pair = pd.concat([replay[replay[LABEL] == 1].head(1), replay[replay[LABEL] == 0].head(1)])
    everything = Detector(detector.model, threshold=0.0, with_ttl=False)
    nothing = Detector(detector.model, threshold=1.01, with_ttl=False)
    assert score(everything, pair)["outcome"].tolist() == [CAUGHT, FALSE_ALARM]
    assert score(nothing, pair)["outcome"].tolist() == [MISSED, PASSED]


def test_text_the_sender_chose_is_cleaned(built):
    detector, replay = built
    hostile = replay.head(3).copy()
    hostile["proto"] = "\x1b[31mudp‮" + "x" * 200
    scored = score(detector, hostile)
    for text in scored["proto"]:
        assert "\x1b" not in text and "‮" not in text
        assert len(text) <= 24


def test_missing_columns_are_refused(built):
    detector, replay = built
    with pytest.raises(ValueError, match="sbytes"):
        score(detector, replay.drop(columns="sbytes"))
    with pytest.raises(ValueError, match=LABEL):
        score(detector, replay.drop(columns=LABEL))


def test_an_empty_batch_scores_to_an_empty_frame(built):
    detector, replay = built
    scored = score(detector, replay.head(0))
    assert scored.empty and list(scored.columns) == SCORED
    assert tally(scored)["flows"] == 0


def test_tally_counts_add_up(built):
    detector, replay = built
    scored = score(detector, replay)
    counts = tally(scored)
    assert counts["flows"] == len(replay)
    assert counts["alerts"] == counts[CAUGHT] + counts[FALSE_ALARM]
    attacks = int((replay[LABEL] == 1).sum())
    assert counts[CAUGHT] + counts[MISSED] == attacks
    assert sum(c["flows"] for c in counts["by_category"].values()) == attacks
    assert NORMAL not in counts["by_category"]


def test_tally_over_batches_matches_tally_over_everything(built):
    detector, replay = built
    parts = [score(detector, batch(replay, p, 50)) for p in range(0, len(replay), 50)]
    assert tally(pd.concat(parts, ignore_index=True)) == tally(score(detector, replay))
