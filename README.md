# cs2-eval

Rates Counter-Strike 2 play after a match, the way a chess engine rates positions.

A chess engine gives every position a score, and a move is good or bad by how much it changes that score. cs2-eval does the same for rounds: a model estimates the chance that the T side wins from the current state, and every kill, damage event, plant and defuse is scored by how much it moved that chance. This is called win probability added (WPA).

![Eval graph of one round](reports/figures/eval_graph.png)

The model is trained on 890 professional CS2 maps and tested on 216 later ones, including the 2026 Cologne Major.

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

pytest                                                      # run the tests
cs2eval analyze samples/falcons-vs-g2-inferno-cologne-2026  # writes an HTML report to reports/html/
cs2eval analyze path/to/match.dem                           # your own CS2 demo
streamlit run app/streamlit_app.py                          # the same report as a web app
```

The trained model and one parsed match are in the repository, so nothing needs to be downloaded. A full demo takes about 15 seconds.

To try a real demo file (543 MB, the same match as the sample):

```bash
curl -L -o falcons-vs-g2.dem "https://huggingface.co/datasets/cs2povarchive/cs2-demos/resolve/fe6882d760d3946fd6a6734c29f9b7e0566b5cc8/iem_cologne_major_2026/2394899-falcons-vs-g2-iem-cologne-major/falcons-vs-g2-m1-inferno.dem"
cs2eval analyze falcons-vs-g2.dem
```

## Results

Every test match was played after every training match. The test set has 4,639 rounds.

| Model | Log loss | Brier | AUC |
|---|---:|---:|---:|
| T win rate of the map | 0.6875 | 0.2472 | 0.548 |
| Logistic regression | 0.4583 | 0.1533 | 0.858 |
| Version 1 of this project, trained on CS:GO | 0.4554 | 0.1530 | 0.857 |
| **LightGBM on CS2 (used)** | **0.4482** | **0.1508** | **0.862** |

Lower log loss and Brier are better. All four are scored on the same game states. The gains are small but consistent when whole matches are resampled:

- 0.0101 in log loss over logistic regression (95% interval 0.0073 to 0.0131)
- 0.0072 over the CS:GO model (0.0046 to 0.0097)

So most of the value is in describing the state well, and a round of CS2 is worth roughly what a round of CS:GO was.

![Calibration](reports/figures/calibration.png)

Predictions are 1.6 percentage points off on average. The weak spot is states the model thinks T is winning: when it says 60% to 85%, T wins about 3 to 6 points less often. CTs won more rounds in the test matches (55.6%) than in the training matches (51.5%), which may be part of the reason.

The parser was checked against the analysis that comes with one of the datasets: on 783 maps, 16,510 of 16,511 rounds have the same winner, start and number of kills. The one other round is missing from that analysis.

More detail:

- [reports/model.md](reports/model.md): metrics by map and by moment in the round
- [reports/ablation.md](reports/ablation.md): which features help, and whether more data would
- [reports/example_match.md](reports/example_match.md): a full match, with the accounting check for every round
- [reports/dataset.md](reports/dataset.md): what the data contains
- [reports/ranking.md](reports/ranking.md): how a WPA ranking differs from kills per round
- [docs/writeup.md](docs/writeup.md): a short write-up of the project

## How it works

1. **Parse.** A demo becomes five tables: rounds, kills, damage, bomb events, and player state twice a second.
2. **Replay.** Each round is replayed to get the state just before and just after every event, and every 5 seconds: players alive, HP, armor, equipment, weapons, grenades, time, score, the bomb, and how far each side is from the bombsites on foot.
3. **Estimate.** LightGBM turns a state into P(T wins). It is constrained so that having more players, HP or equipment never lowers a side's chance.
4. **Score.** An event is worth the change it caused. The acting player gets it and the victim loses the same amount. Kill credit is shared with teammates who damaged or flashed the victim.
5. **Balance the books.** Change between events (time passing, movement, the bomb timer) goes to an unattributed bucket. In every round, attributed plus unattributed equals the outcome minus the starting chance.

Walking distances are learned from where players in the training matches actually walked, so walls, stairs and drops count. The exact rules, with reasons, are in [DECISIONS.md](DECISIONS.md).

## Limitations

- **Professional matches only.** Values may not fit ordinary matchmaking.
- **Few or no examples of some maps.** Train and Vertigo have three training maps each, and Cache none. On the one Cache map in the test set the model did clearly worse. Hostage maps are refused.
- **A defuse in progress is invisible.** The model sees the bomb timer but not the defuse, so the player who finishes a late defuse can get too much credit. The eval graph above shows this: T's chance rises until the defuse lands.
- **Utility earns nothing by itself.** A smoke that wins a site is not credited to whoever threw it.
- **WPA describes what happened, not skill.** It credits the player who got the kill, not the teammate who made it possible, and one match is a small sample.
- **"Blunder" is only a label for a big swing against the favourite.** The model can't tell a mistake from a good opponent.

## Reproduce the results

```bash
python scripts/download_data.py    # about 2 hours and 520 GB of traffic; demos are deleted once parsed
python -m cs2eval.dataset          # writes data/states.parquet and reports/dataset.md
python -m cs2eval.train            # writes the model and reports/model.md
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
