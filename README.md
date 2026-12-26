# cs2-eval

Rates Counter-Strike 2 play after a match, the way a chess engine rates positions.

A chess engine gives every position a score, and a move is good or bad by how much it changes that score. cs2-eval does the same for rounds: a model estimates the chance that the T side wins from the current state, and every kill, damage event, plant and defuse is scored by how much it moved that chance. This is called win probability added (WPA).

![The 2D replay, with the two win-chance bars](reports/figures/replay.png)

The model is trained on 890 professional CS2 maps and tested on 216 later ones, including the 2026 Cologne Major.

## What you get

**A 2D replay in the browser.** Drop in a demo and watch the match from above, with:

- two bars: the chance of winning the round, and the chance of winning the map
- players, view directions, shots, smokes, fires, HE explosions and flashes, with a line to everyone who got blinded
- each team's round type (pistol, eco, force, half buy, full buy) and money
- a label on the plays that mattered, from brilliant (!!) to blunder (??)

**An HTML report**, with an eval graph for each round, each player's WPA, how often they earned each label, and the 10 biggest swings.

![Eval graph of one round](reports/figures/eval_graph.png)

## Run it

You need Python 3.11, 3.12 or 3.13.

```bash
git clone https://github.com/Myzda/cs2-eval.git
cd cs2-eval
python -m venv .venv && source .venv/bin/activate
pip install -e '.[dev]'

cs2eval serve                                               # the 2D replay website, with a sample match
pytest                                                      # run the tests
cs2eval analyze samples/falcons-vs-g2-inferno-cologne-2026  # writes an HTML report to reports/html/
cs2eval analyze path/to/match.dem                           # your own CS2 demo
cs2eval replay path/to/match.dem                            # its 2D replay as one HTML file
streamlit run app/streamlit_app.py                          # the same report as a web app
```

The trained model and one parsed match are in the repository, so nothing needs to be downloaded. A full demo takes about 30 seconds.

The replay uses Valve's own radar images, downloaded once to your computer the first time. Without a connection, or with `CS2EVAL_DRAWN_MAPS=1`, it uses maps drawn from where players walked, as in the picture above. There is also a `Dockerfile` for running the site on a server, which has not been tested yet.

To try a real demo file (543 MB, the same match as the sample):

```bash
curl -L -o falcons-vs-g2.dem "https://huggingface.co/datasets/cs2povarchive/cs2-demos/resolve/fe6882d760d3946fd6a6734c29f9b7e0566b5cc8/iem_cologne_major_2026/2394899-falcons-vs-g2-iem-cologne-major/falcons-vs-g2-m1-inferno.dem"
cs2eval analyze falcons-vs-g2.dem
```

## Results

Every test match was played after every training match. The test set has 4,639 rounds.

| Chance of winning the round | Log loss | Brier | AUC |
|---|---:|---:|---:|
| T win rate of the map | 0.6871 | 0.2470 | 0.547 |
| Logistic regression | 0.4469 | 0.1495 | 0.864 |
| LightGBM | 0.4369 | 0.1469 | 0.869 |
| Neural network | 0.4348 | 0.1461 | 0.870 |
| **Both averaged (used)** | **0.4340** | **0.1460** | **0.870** |

| Chance of winning the map | Log loss | Brier |
|---|---:|---:|
| Always 50% | 0.6931 | 0.2500 |
| Score only | 0.4806 | 0.1588 |
| Score and current round | 0.4676 | 0.1541 |
| **Score, current round and economy (used)** | **0.4645** | **0.1529** |

Lower log loss and Brier are better.

**Compared with version 2**, on the 203,653 moments both can score, log loss went from 0.4482 to 0.4430. That is a gain of 0.0053 (95% interval 0.0039 to 0.0066): real, but small. More than half of it comes from averaging LightGBM with a small neural network, which makes different mistakes. Version 1, trained on CS:GO, scored 0.4554 on version 2's test moments. The table above also counts moments during a defuse, which version 2 could not see and which are easier.

### What helped and what didn't

Each group of information was added on its own and kept only if it improved predictions on training matches the model had not seen. The test matches were not used to choose.

| Group | Round model | Map model |
|---|---|---|
| Trading: who can trade whom, and kills that can still be traded | **helped** | |
| Positioning: crossfires, flanks, who is watching whom | **helped** | |
| Gun matchups, ammo and range | no clear effect | |
| Smokes, fires and blinded players | no clear effect | |
| What each team knows about the enemy | no clear effect | |
| Round type | no clear effect, shown in the replay | |
| How health and weapons are spread | made it worse | |
| Money, loss bonus and next round's buy | made it worse | **helped** |

Players alive, health, armor and equipment already explain most of a round, so there is little left for the rest to add.

![Calibration](reports/figures/calibration.png)

Predictions are 1.3 percentage points off on average. The weak spot is states the model thinks T is winning: when it says 60% to 90%, T wins about 2 to 3 points less often. CTs won more rounds in the test matches (55.6%) than in the training matches (51.5%), which may be part of the reason.

The parser was checked against the analysis that comes with one of the datasets: on 783 maps, 16,510 of 16,511 rounds have the same winner, start and number of kills. The one other round is missing from that analysis.

More detail:

- [reports/model.md](reports/model.md): metrics by map and by moment in the round
- [reports/match_model.md](reports/match_model.md): the map-winning model
- [reports/features.md](reports/features.md): the test of each group, with the numbers
- [reports/ablation.md](reports/ablation.md): which features help, and whether more data would
- [reports/example_match.md](reports/example_match.md): a full match, with the accounting check for every round
- [reports/dataset.md](reports/dataset.md): what the data contains
- [reports/ranking.md](reports/ranking.md): how a WPA ranking differs from kills per round
- [docs/writeup.md](docs/writeup.md): a short write-up of the project

## How it works

1. **Parse.** A demo becomes five tables: rounds, kills, damage, bomb events, and player state twice a second.
2. **Replay.** Each round is replayed to get the state just before and just after every event, and every 5 seconds: players alive, HP, armor, equipment, weapons, grenades, time, score, the bomb, how far each side is from the bombsites on foot, who can trade whom, and who is watching whom.
3. **Estimate.** LightGBM and a small neural network each turn a state into P(T wins), and their answers are averaged. LightGBM is constrained so that having more players, HP or equipment never lowers a side's chance.
4. **Score.** An event is worth the change it caused. The acting player gets it and the victim loses the same amount. Kill credit is shared with teammates who damaged or flashed the victim.
5. **Label.** A big gain is good, great or brilliant. A costly death is an inaccuracy, a mistake or a blunder, but only if no teammate was in place to trade it. A teammate who was in place and didn't take the trade gets a missed trade.
6. **Balance the books.** Change between events (time passing, movement, the bomb timer) goes to an unattributed bucket. In every round, attributed plus unattributed equals the outcome minus the starting chance.

Walking distances are learned from where players in the training matches actually walked, so walls, stairs and drops count. Whether a player can see another is judged the same way: a line that stays over walked ground counts as open.

The chance of winning the map combines the exact value of the score, the chance of winning the current round, and what each team can afford next. The exact rules, with reasons, are in [DECISIONS.md](DECISIONS.md).

## Limitations

- **Professional matches only.** Values may not fit ordinary matchmaking.
- **Few or no examples of some maps.** Train and Vertigo have three training maps each, and Cache none. On the one Cache map in the test set the model did clearly worse. Hostage maps are refused.
- **The last seconds of a contested defuse are rough.** With a T still alive, the model reacts too slowly as the defuse nears its end, because there are few examples.
- **Lines of sight are an estimate.** They are weakest on Nuke, where the floors overlap, and don't know about boxes you can see over.
- **The map model treats both teams as equally strong.** It does not know who is playing.
- **Utility earns nothing by itself.** A smoke that wins a site is not credited to whoever threw it.
- **WPA describes what happened, not skill.** It credits the player who got the kill, not the teammate who made it possible, and one match is a small sample.
- **Labels are not the best move.** A chess engine knows what you should have played; this model only sees what happened. A blunder may also be a good shot by the enemy.

## Reproduce the results

```bash
pip install -e '.[train]'          # PyTorch, only needed for training
python scripts/download_data.py    # about 2 hours and 520 GB of traffic; demos are deleted once parsed
python -m cs2eval.dataset          # writes data/states.parquet and reports/dataset.md
python -m cs2eval.groups           # writes reports/features.md: which groups of features help
python -m cs2eval.train            # writes both models, reports/model.md and reports/match_model.md
python -m cs2eval.mapdraw          # draws the fallback maps
python -m cs2eval.ranking          # writes reports/ranking.md
python -m cs2eval.ablation         # writes reports/ablation.md
cs2eval analyze samples/falcons-vs-g2-inferno-cologne-2026 --markdown reports/example_match.md
python scripts/make_figures.py
```

The download can be stopped and restarted. Set `HF_TOKEN` to a read-only Hugging Face token for a higher rate limit. The sample is fixed by a seed and pinned dataset revisions, and every file used is listed in [data/manifest.csv](data/manifest.csv).

## Data credits

Demos come from three public datasets on Hugging Face, whose authors collected them from HLTV:

- [blanchon/cs2_dataset_demo](https://huggingface.co/datasets/blanchon/cs2_dataset_demo), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/): most of the training set
- [skkwowee/chimera-cs2](https://huggingface.co/datasets/skkwowee/chimera-cs2), MIT: training and test
- [cs2povarchive/cs2-demos](https://huggingface.co/datasets/cs2povarchive/cs2-demos), Apache-2.0: most of the test set, and the match in `samples/`, which is reduced to the fields this project reads

The WPA approach follows Xenopoulos et al., [Valuing Player Actions in Counter-Strike: Global Offensive](https://arxiv.org/pdf/2011.01324) (2020). Demos are parsed with [demoparser2](https://github.com/LaihoE/demoparser).
