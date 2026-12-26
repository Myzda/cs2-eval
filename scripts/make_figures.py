"""Draw the README's example eval graph from the sample match."""

from pathlib import Path

from cs2eval.demo import load_match
from cs2eval.model import WinProbModel
from cs2eval.report import round_figure, round_title
from cs2eval.wpa import analyze

ROUND = 17
a = analyze(load_match(next(Path("samples").glob("*.json.xz"))), WinProbModel.load())
fig = round_figure(a, ROUND)
title = round_title(a.rounds.filter(a.rounds["round_num"] == ROUND).row(0, named=True))
fig.update_layout(title=dict(text=title, font_size=15), width=1000, height=480, margin_t=90)
fig.write_image("reports/figures/eval_graph.png", scale=2)
