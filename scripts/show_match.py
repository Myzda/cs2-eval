"""M2 check: print round and kill counts, and plot one round's kill positions."""

import sys
from pathlib import Path

import plotly.graph_objects as go
import polars as pl

from cs2eval.demo import load_match

src, out = sys.argv[1], Path(sys.argv[2] if len(sys.argv) > 2 else "reports/figures/kill_positions.png")
m = load_match(src)
print(f"{m.meta['match_name']} {m.meta['map_name']} {m.meta['date']}")
print(f"rounds: {m.rounds.height}  kills: {m.kills.height}  damages: {m.damages.height}  "
      f"bomb events: {m.bomb.height}  player rows: {m.players.height}  dropped: {m.dropped_rounds}")
rn = m.kills.group_by("round_num").len().sort(["len", "round_num"], descending=[True, False])["round_num"][0]
k = m.kills.filter(pl.col("round_num") == rn)
path = m.players.filter((pl.col("round_num") == rn) & pl.col("alive"))
fig = go.Figure(go.Scatter(x=path["x"], y=path["y"], mode="markers", name="player paths",
                           marker=dict(size=3, color="#d5d5d5")))
for side, color in (("CT", "#257de0"), ("T", "#f47230")):
    s = k.filter(pl.col("victim_side") == side)
    fig.add_scatter(x=s["victim_x"], y=s["victim_y"], mode="markers+text", text=s["victim_name"],
                    textposition="top center", name=f"{side} death",
                    marker=dict(size=11, color=color, line=dict(width=2, color="white")))
fig.update_layout(title=f"{m.meta['map_name']}, round {rn}: where players died", template="simple_white",
                  width=850, height=750, font=dict(family="sans-serif", color="#191919"))
fig.update_yaxes(scaleanchor="x", title="y (game units)")
fig.update_xaxes(title="x (game units)")
out.parent.mkdir(parents=True, exist_ok=True)
fig.write_image(out, scale=2)
print("saved", out)
