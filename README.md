# cs2-eval

Rates Counter-Strike play after a match, the way a chess engine rates positions.

A chess engine gives every position a score, and a move is good or bad by how much it changes that score. cs2-eval does the same for rounds: a model estimates the chance that the T side wins from the current state, and every kill, damage event, plant and defuse is scored by how much it moved that chance. This is called win probability added (WPA).

![Eval graph of one round](reports/figures/eval_graph.png)

> **Read this first.** The model was trained on **CS:GO** professional matches, not CS2. The planned CS2 demo dataset was no longer available, so the project uses the plan's fallback, [ESTA](https://github.com/pnxenopoulos/esta). The CS2 `.dem` parser is written and tested against simulated `demoparser2` output, but it **has not been run on a real CS2 demo**, because none was available from the allowed sources.

## What you get

For one match, an HTML report with:

- an eval graph for each round, with every event marked
- each player's WPA per round and for the match
- the 10 biggest swings, split into key plays and blunders

## Run it

You need Python 3.11, 3.12 or 3.13.

```bash
git clone https://github.com/Myzda/cs2-eval.git
cd cs2-eval
python -m venv .venv && source .venv/bin/activate
pip install -e '.[dev]'

pytest                                                        # run the tests
cs2eval analyze samples/pgl-antwerp-2022-mirage.json.xz       # writes reports/html/pgl-antwerp-2022-mirage.html
cs2eval analyze path/to/demo.dem                              # your own CS2 demo
streamlit run app/streamlit_app.py                            # the same report as a web app
```

The trained model and one sample match are in the repository, so nothing needs to be downloaded.

## Results

Trained on 243 maps from January 2021 to January 2022, tested on 57 later maps (1,561 rounds). No match is in both sets.

| Model | Log loss | Brier | AUC |
|---|---:|---:|---:|
| T win rate of the map | 0.6899 | 0.2484 | 0.497 |
| Logistic regression | 0.4567 | 0.1525 | 0.857 |
| **LightGBM (used)** | **0.4462** | **0.1492** | **0.863** |

Lower log loss and Brier are better. The gain over logistic regression is small but consistent: 0.0105 in log loss, 95% interval 0.0066 to 0.0145 when resampling whole matches. On de_overpass, logistic regression was slightly better.

![Calibration](reports/figures/calibration.png)

Predictions are close to what happened: on average 1.4 percentage points off. They run a few points too high for T when the model says 45% to 65%.

More detail:

- [reports/model.md](reports/model.md): metrics by map and by moment in the round
- [reports/example_match.md](reports/example_match.md): a full match, with the accounting check for every round
- [reports/dataset.md](reports/dataset.md): what the data contains
- [reports/ranking.md](reports/ranking.md): how a WPA ranking differs from kills per round
- [docs/writeup.md](docs/writeup.md): a short write-up of the project

## How it works

1. **Parse.** A match becomes five tables: rounds, kills, damage, bomb events, and player state twice a second. CS2 demos and ESTA files produce the same tables.
2. **Replay.** Each round is replayed to get the state just before and just after every event, and every 5 seconds: players alive, HP, armor, equipment, defusers, time, bomb, score, and each side's distance to the bombsites.
3. **Estimate.** LightGBM turns a state into P(T wins). It is constrained so that having more players, HP or equipment never lowers a side's chance.
4. **Score.** An event is worth the change it caused. The acting player gets it and the victim loses the same amount. Kill credit is shared with teammates who damaged or flashed the victim.
5. **Balance the books.** Change between events (time passing, movement, the bomb timer) goes to an unattributed bucket. In every round, attributed plus unattributed equals the outcome minus the starting chance.

The exact rules, with reasons, are in [DECISIONS.md](DECISIONS.md).

## Limitations

- **Trained on CS:GO.** CS2 has the same objective and similar maps, but shorter matches, different economy details, smokes that react to bullets, and maps the model has never seen, such as Anubis. For an unknown map the model ignores the map name.
- **CS2 demo parsing is not verified on a real demo**, as explained above.
- **Professional matches only.** Values may not fit ordinary matchmaking.
- **Utility and positioning are barely modelled.** A smoke or a good position earns nothing by itself, and bombsite distance is a straight line, ignoring walls.
- **WPA describes what happened, not skill.** It credits the player who got the kill, not the teammate who made it possible, and one match is a small sample.
- **"Blunder" is only a label for a big swing against the favourite.** The model can't tell a mistake from a good opponent.

## Reproduce the results

```bash
python scripts/download_data.py --maps 300      # about 10 minutes, one file at a time
python -m cs2eval.dataset                       # writes data/states.parquet and reports/dataset.md
python -m cs2eval.train                         # writes the model and reports/model.md
cs2eval analyze samples/pgl-antwerp-2022-mirage.json.xz --markdown reports/example_match.md
python -m cs2eval.ranking                       # writes reports/ranking.md
python scripts/make_figures.py
```

The sample of maps is fixed by a seed and a pinned ESTA revision. The files used are listed in [data/manifest.csv](data/manifest.csv).

## Data credits

- **ESTA** (Esports Trajectories and Actions) by Peter Xenopoulos and contributors, [github.com/pnxenopoulos/esta](https://github.com/pnxenopoulos/esta), licensed [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The file in `samples/` is one ESTA match reduced to the fields this project reads, and stays under the same licence.
- The WPA approach follows Xenopoulos et al., [Valuing Player Actions in Counter-Strike: Global Offensive](https://arxiv.org/pdf/2011.01324) (2020).
- CS2 demos are parsed with [demoparser2](https://github.com/LaihoE/demoparser).
