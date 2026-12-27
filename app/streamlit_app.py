"""Streamlit app: upload a demo or pick a sample, and see the report."""

import tempfile
from pathlib import Path

import streamlit as st

from cs2eval.demo import load_match
from cs2eval.model import WinProbModel
from cs2eval.report import (clock, describe, final_score, left_out, round_figure, round_title,
                            swing_size, to_html, play_counts)
from cs2eval.plays import LABELS
from cs2eval.wpa import analyze

SAMPLES = sorted(p for p in (Path(__file__).parents[1] / "samples").iterdir() if p.is_dir())

st.set_page_config(page_title="cs2-eval", layout="wide")


@st.cache_resource
def model():
    return WinProbModel.load()


@st.cache_data(max_entries=4, show_spinner="Analyzing the match…")
def run_sample(path: str):
    a = analyze(load_match(path), model())
    return a, to_html(a)


@st.cache_data(max_entries=4, show_spinner="Analyzing the match…")
def run_upload(name: str, file_id: str, _upload):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / Path(name).name
        path.write_bytes(_upload.getbuffer())
        a = analyze(load_match(path), model())
    return a, to_html(a)


st.title("cs2-eval")
st.write("Rates every play in a match by how much it changed the chance of winning the round.")
upload = st.file_uploader("Upload a CS2 demo (.dem)", type=["dem"])
sample = st.selectbox("Or pick a sample", SAMPLES, format_func=lambda p: p.name)

if upload is None and sample is None:
    st.stop()
name = upload.name if upload is not None else sample.name
try:
    a, page = run_upload(name, upload.file_id, upload) if upload is not None else run_sample(str(sample))
except Exception as e:  # demoparser2 raises plain Exceptions on broken files
    st.error(f"Could not analyze {name}: {e}")
    st.stop()

t0, s0, t1, s1 = final_score(a)
st.header(f"{t0} {s0}\u2013{s1} {t1}")
st.caption(a.match.meta["map_name"])
if left_out(a):
    st.info(left_out(a))
st.download_button("Download the full HTML report", page, f"{name.split('.')[0]}.html", "text/html")

st.subheader("Players")
st.dataframe(
    [{"Player": p["name"], "Team": p["team"], "K": p["kills"], "D": p["deaths"],
      "WPA": round(p["wpa"], 2), "Per round": round(p["wpa_per_round"], 3),
      "Kills": round(p["from_kills"], 2), "Damage, assists": round(p["from_damage_assists"], 2),
      "Bomb": round(p["from_bomb"], 2), "Dying": round(p["from_dying"], 2),
      "Own goals": round(p["from_own_goals"], 2)} for p in a.players().iter_rows(named=True)],
    hide_index=True)

st.subheader("Plays")
names, counts = play_counts(a)
st.dataframe([{"Player": p["name"], **{n: counts.get(p["player_id"], {}).get(k, 0) for k, n in zip(LABELS, names)}}
              for p in a.players().iter_rows(named=True)], hide_index=True)

st.subheader("Biggest swings")
st.dataframe(
    [{"Type": e["type"], "Round": e["round_num"], "Time": clock(e["seconds"]),
      "What happened": describe(e), "T win chance": f"{e['wp_before']:.0%} \u2192 {e['wp_after']:.0%}",
      "Swing": swing_size(e)}
     for e in a.swings().iter_rows(named=True)], hide_index=True)

st.subheader("Eval graph")
rounds = {r["round_num"]: r for r in a.rounds.iter_rows(named=True)}
rn = st.select_slider("Round", list(rounds))
st.write(round_title(rounds[rn]))
st.plotly_chart(round_figure(a, rn))

st.subheader("WPA per round")
grid = a.player_rounds().join(a.players().select("player_id", "name"), on="player_id")
st.dataframe(grid.with_columns(grid["wpa"].round(2)).pivot("round_num", index="name", values="wpa"),
             hide_index=True)
