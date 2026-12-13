import tomllib

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest
from test_replay import labelled

from nids import data
from nids.data import ROOT

APP = ROOT / "app" / "dashboard.py"
CONFIG = ROOT / ".streamlit" / "config.toml"


@pytest.fixture
def train(monkeypatch):
    df = labelled()
    files = {"train": df, "test": labelled(300, seed=9)}
    monkeypatch.setattr(data, "load", lambda split: files[split])
    st.cache_resource.clear()
    yield df
    st.cache_resource.clear()


def started() -> AppTest:
    return AppTest.from_file(str(APP), default_timeout=120).run()


def click(at: AppTest, label: str) -> AppTest:
    return next(b for b in at.button if b.label == label).click().run()


def tiles(at: AppTest) -> dict[str, int]:
    return {m.label: int(m.value.replace(",", "")) for m in at.metric}


def test_starts_empty_without_ttl(train):
    at = started()
    assert not at.exception
    assert set(tiles(at).values()) == {0}
    assert "without TTL" in at.caption[0].value
    assert at.dataframe[0].value.empty


def test_step_replays_one_batch(train):
    at = click(started(), "Step")
    assert tiles(at)["Flows replayed"] == 100
    assert not at.session_state["playing"]


def test_stepping_past_the_end_stops_and_counts_add_up(train):
    at = started()
    at.slider[0].set_value(500).run()
    at = click(at, "Step")
    first = tiles(at)["Flows replayed"]
    assert 0 < first < 500  # 20% of 1,000 synthetic flows: all of them in one step
    at = click(click(at, "Step"), "Step")
    counts = tiles(at)
    assert counts["Flows replayed"] == first
    replayed = train[train["id"].isin(_replayed(at))]
    assert len(replayed) == first
    attacks = int((replayed["label"] == 1).sum())
    assert counts["Alerts"] - counts["False alarms"] + counts["Missed attacks"] == attacks


def test_alert_feed_shows_reasons_and_no_raw_label(train):
    at = click(started(), "Step")
    feed = at.dataframe[0].value
    assert len(feed) > 0
    assert (feed["reasons"] != "").all()
    assert "alert" not in feed.columns
    assert set(feed["outcome"]) <= {"caught", "false alarm"}


def test_reset_clears_the_replay(train):
    at = click(click(started(), "Step"), "Reset")
    assert set(tiles(at).values()) == {0}


def test_switching_model_resets_and_refits_with_ttl(train):
    at = click(started(), "Step")
    at.radio[0].set_value("with TTL").run()
    assert not at.exception
    assert set(tiles(at).values()) == {0}
    assert "with TTL" in at.caption[0].value and "without" not in at.caption[0].value


def test_switching_to_the_test_file_resets_and_replays_it(train):
    at = click(started(), "Step")
    at.radio[1].set_value("official test file").run()
    assert not at.exception
    assert set(tiles(at).values()) == {0}
    assert "official test file" in at.caption[0].value
    at.slider[0].set_value(500).run()
    at = click(at, "Step")
    assert tiles(at)["Flows replayed"] == 300  # the whole synthetic test file, not validation


def test_test_file_uses_the_validation_threshold(train):
    at = started()
    before = at.caption[0].value.split("threshold ")[1].split(" ")[0]
    at.radio[1].set_value("official test file").run()
    assert at.caption[0].value.split("threshold ")[1].split(" ")[0] == before


def test_missing_test_file_shows_an_error(monkeypatch):
    df = labelled()

    def load(split):
        if split == "test":
            raise data.DataError("UNSW_NB15_testing-set.csv is missing")
        return df

    monkeypatch.setattr(data, "load", load)
    st.cache_resource.clear()
    at = started()
    at.radio[1].set_value("official test file").run()
    assert not at.exception
    assert "testing-set.csv is missing" in at.error[0].value


def test_play_and_pause_set_the_state(train):
    at = click(started(), "Play")
    assert at.session_state["playing"]
    assert not click(at, "Pause").session_state["playing"]


def test_missing_data_shows_an_error_not_a_trace(monkeypatch):
    def refuse(split):
        raise data.DataError("UNSW_NB15_training-set.csv is missing")

    monkeypatch.setattr(data, "load", refuse)
    st.cache_resource.clear()
    at = started()
    assert not at.exception
    assert "is missing" in at.error[0].value
    assert not at.metric


def test_server_is_local_only_and_sends_no_usage_stats():
    config = tomllib.loads(CONFIG.read_text())
    assert config["server"]["address"] == "127.0.0.1"
    assert config["server"]["enableXsrfProtection"] is True
    assert config["browser"]["gatherUsageStats"] is False


def test_page_never_renders_raw_html():
    source = APP.read_text()
    assert "unsafe_allow_html" not in source
    assert "st.html" not in source


def _replayed(at: AppTest) -> set:
    return {i for part in at.session_state["scored"] for i in part["id"]}
