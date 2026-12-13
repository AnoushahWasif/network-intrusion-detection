"""Replay held-out flows through the detector and show alerts as they fire.

    uv run streamlit run app/dashboard.py

Read-only and local: it reads the pinned data files, fits the model in memory, and listens on
127.0.0.1 only (.streamlit/config.toml). All the logic is in nids.replay. The flows are either the
validation rows or the official test file; the model and its threshold are the same for both.
"""

import pandas as pd
import streamlit as st

from nids import data, replay

FEED_ROWS = 200
NARROW = ["id", "proto", "service", "state", "outcome"]
SPEEDS = {"slow (2 s)": 2.0, "normal (1 s)": 1.0, "fast (0.25 s)": 0.25}
MODELS = {"without TTL (recommended)": False, "with TTL": True}
SOURCES = {
    "validation": "UNSW-NB15 validation flows (never trained on)",
    "official test file": "UNSW-NB15 official test file (scored once on day 9)",
}

st.set_page_config(page_title="NIDS replay", layout="wide")


@st.cache_resource(show_spinner="Fitting LightGBM on the training file (about a minute)...")
def detector(with_ttl: bool) -> tuple[replay.Detector, pd.DataFrame]:
    return replay.build(data.load("train"), with_ttl=with_ttl)


@st.cache_resource(show_spinner="Loading the test file...")
def test_flows() -> pd.DataFrame:
    return replay.replay_order(data.load("test"))


def reset() -> None:
    st.session_state.position = 0
    st.session_state.scored = []
    st.session_state.playing = False


def step(det: replay.Detector, flows: pd.DataFrame, size: int) -> None:
    chunk = replay.batch(flows, st.session_state.position, size)
    if chunk.empty:
        st.session_state.playing = False
        return
    st.session_state.scored.append(replay.score(det, chunk))
    st.session_state.position += len(chunk)


def nothing_yet() -> pd.DataFrame:
    return pd.DataFrame(
        {c: pd.Series(dtype=bool if c == "alert" else object) for c in replay.SCORED}
    )


if "position" not in st.session_state:
    reset()

with st.sidebar:
    st.header("Replay")
    model = st.radio("Model", list(MODELS), on_change=reset)
    source = st.radio("Flows", list(SOURCES), on_change=reset)
    size = st.slider("Flows per tick", 10, 500, 100, step=10)
    speed = st.selectbox("Tick every", list(SPEEDS), index=1)
    play, pause = st.columns(2)
    if play.button("Play", width="stretch"):
        st.session_state.playing = True
    if pause.button("Pause", width="stretch"):
        st.session_state.playing = False
    one, again = st.columns(2)
    stepped = one.button("Step", width="stretch")
    again.button("Reset", on_click=reset, width="stretch")

st.title("Network intrusion replay")

try:
    det, flows = detector(MODELS[model])
    if source == "official test file":
        flows = test_flows()
except data.DataError as exc:
    st.error(f"Can't load the data: {exc}")
    st.stop()

st.caption(
    f"{SOURCES[source]}, in a fixed shuffled order. "
    f"LightGBM {'with' if det.with_ttl else 'without'} TTL, alert threshold "
    f"{det.threshold:.3f} (set at a 1% false-positive rate on the validation flows)."
)

if stepped:
    st.session_state.playing = False
    step(det, flows, size)


@st.fragment(run_every=SPEEDS[speed] if st.session_state.playing else None)
def live() -> None:
    if st.session_state.playing:
        step(det, flows, size)
        if not st.session_state.playing:
            st.rerun()  # the replay ended: a full rerun drops the fragment's timer
    parts = st.session_state.scored
    scored = pd.concat(parts, ignore_index=True) if parts else nothing_yet()
    counts = replay.tally(scored)

    done = counts["flows"] / len(flows)
    st.progress(min(done, 1.0), text=f"{counts['flows']:,} of {len(flows):,} flows")
    tiles = st.columns(4)
    tiles[0].metric("Flows replayed", f"{counts['flows']:,}")
    tiles[1].metric("Alerts", f"{counts['alerts']:,}")
    tiles[2].metric("False alarms", f"{counts[replay.FALSE_ALARM]:,}")
    tiles[3].metric("Missed attacks", f"{counts[replay.MISSED]:,}")

    feed, categories = st.columns([5, 2])
    alerts = scored[scored["alert"]].iloc[::-1].head(FEED_ROWS)
    feed.subheader(f"Alerts, newest first (last {FEED_ROWS})")
    feed.dataframe(
        alerts.drop(columns="alert"),
        hide_index=True,
        column_config={
            **{c: st.column_config.Column(width="small") for c in NARROW},
            "score": st.column_config.NumberColumn(format="%.3f", width="small"),
            "reasons": st.column_config.Column(width="large"),
        },
    )
    categories.subheader("Caught so far")
    categories.dataframe(
        pd.DataFrame(
            [
                {"category": c, **v, "recall": v["caught"] / v["flows"]}
                for c, v in counts["by_category"].items()
            ],
            columns=["category", "flows", "caught", "recall"],
        ),
        hide_index=True,
        column_config={"recall": st.column_config.NumberColumn(format="%.2f")},
    )


live()
