"""Draw the README's example eval graph: the round with the biggest swing in the sample match."""

from pathlib import Path

from cs2eval.demo import load_match
from cs2eval.model import WinProbModel
from cs2eval.report import round_figure, round_title
from cs2eval.wpa import analyze

a = analyze(load_match(next(p for p in Path("samples").iterdir() if p.is_dir())), WinProbModel.load())
rn = a.swings()["round_num"][0]
fig = round_figure(a, rn)
title = round_title(a.rounds.filter(a.rounds["round_num"] == rn).row(0, named=True))
fig.update_layout(title=dict(text=title, font_size=15), width=1000, height=480, margin_t=90)
fig.write_image("reports/figures/eval_graph.png", scale=2)
print("round", rn)
