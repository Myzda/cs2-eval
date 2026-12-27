# cs2-eval

Rates Counter-Strike 2 play after a match, the way a chess engine rates positions.

A chess engine gives every position a score, and a move is good or bad by how much it changes that score. cs2-eval does the same for rounds: a model estimates the chance that the T side wins from the current state, and every kill, damage event, plant and defuse is scored by how much it moved that chance. This is called win probability added (WPA).

![A round in the 2D replay: two kills turn the win chance around](reports/figures/replay.webp)

**[Try it in your browser](https://myzda.github.io/cs2-eval/)** with a sample match, nothing to install.

The model is trained on 4,243 professional CS2 maps and tested on 395 later ones.

## What you get

Drop in a demo and watch the match from above, in your browser. Nothing is uploaded: everything runs on your own computer.

<table>
<tr>
<td width="50%" valign="top"><img src="reports/figures/labels.webp" alt="A brilliant kill and a blunder get their labels on the map"><br><b>Every play that mattered gets a label</b>, from brilliant (!!) to blunder (??), as in chess.</td>
<td width="50%" valign="top"><img src="reports/figures/loadout.webp" alt="A card with a player's health, guns and grenades"><br><b>Hover over a player</b> to see their health, armor, money, guns and grenades at that moment.</td>
</tr>
<tr>
<td valign="top"><img src="reports/figures/utility.webp" alt="A flashbang blinds two players"><br><b>Shots and grenades</b>: smokes, fires, HE grenades and flashes, who was blinded and for how long.</td>
<td valign="top"><img src="reports/figures/round_end.webp" alt="The banner after a defused bomb"><br><b>Every round ends with a summary</b>: the score, the chance to win the map and the best player.</td>
</tr>
</table>

**The timeline** shows the win chance for the whole round, with the biggest plays marked. Drag it to any moment.

![Pointing at the labels on the timeline, then dragging it](reports/figures/timeline.webp)

<details>
<summary><b>All features</b></summary>

**Win chances**
- Two bars: the chance to win the round and the chance to win the map. Hover over a side to see how many points it is ahead.
- How much every kill, plant and defuse changed the round
- Seven labels: brilliant, great, good, inaccuracy, mistake, blunder and missed trade
- The biggest swings of the match; click one to watch it
- Each player's total over the match

**The map**
- Players with their view direction, health and name
- Lines of fire that end at the player or wall they hit (where a miss ends is an estimate)
- Smokes, fires, HE grenades and flashes, with the paths they were thrown along
- The bomb: carried, dropped, planted with its countdown, defused or exploded
- Both floors of maps like Nuke, and place names you can turn off

**The teams**
- Round type (pistol, eco, force, half buy, full buy) and money
- Everybody's health, weapon and full loadout

**Around it**
- Works with professional, Premier and Competitive demos. Matchmaking has its own correction, because leads are lost more often there.
- Speeds from 0.5× to 4×, and jumps from event to event
- Save a match as one file that opens in any browser, to send to a friend
- Works on phones, and without animations for people who turned them off

</details>

**There is also a report** as one HTML file (`cs2eval analyze`), with an eval graph for each round, each player's WPA, how often they earned each label, and the 10 biggest swings.

![Eval graph of one round](reports/figures/eval_graph.png)

## Run it

Paste one line into a terminal. You don't need Python or anything else beforehand.

**Windows** (PowerShell):

```powershell
powershell -ExecutionPolicy Bypass -c "irm https://raw.githubusercontent.com/Myzda/cs2-eval/main/install.ps1 | iex"
```

**Mac and Linux:**

```bash
curl -fsSL https://raw.githubusercontent.com/Myzda/cs2-eval/main/install.sh | sh
```

This sets everything up, starts the website and opens it in your browser. After that, start it with **CS2 Eval** on your desktop (on Linux: in the applications menu). Close its window to stop it. Paste the same line again to update.

Everything is in one folder, about 800 MB: `%LOCALAPPDATA%\cs2-eval` on Windows, `~/.local/share/cs2-eval` on a Mac or Linux. To uninstall, delete it and the shortcut.

<details>
<summary>Without the terminal line</summary>

Click **Code**, then **Download ZIP** at the top of this page, and unpack it.

- **Windows:** double-click `Install on Windows.bat` in the unpacked folder. If Windows warns about an unknown file, choose "More info" and "Run anyway".
- **Mac and Linux:** open a terminal, type `sh` and a space, drag `install.sh` into the window and press Enter.

</details>

### For developers

With Python 3.11, 3.12 or 3.13:

```bash
git clone https://github.com/Myzda/cs2-eval.git
cd cs2-eval
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e '.[dev]'

cs2eval serve                                               # the 2D replay website, with a sample match
pytest                                                      # run the tests
cs2eval analyze samples/falcons-vs-g2-inferno-cologne-2026  # writes an HTML report to reports/html/
cs2eval analyze path/to/match.dem                           # your own CS2 demo
cs2eval replay path/to/match.dem                            # its 2D replay as one HTML file
streamlit run app/streamlit_app.py                          # the same report as a web app
```

The trained model and one parsed match are in the repository, so nothing needs to be downloaded. A full demo takes 20 to 40 seconds.

The replay uses Valve's own radar images, downloaded once to your computer the first time. Without a connection, or with `CS2EVAL_DRAWN_MAPS=1`, it uses maps drawn from where players walked, as in the picture above. There is also a `Dockerfile` for running the site on a server, which has not been tested yet.

To try a real demo file (543 MB, the same match as the sample):

```bash
curl -L -o falcons-vs-g2.dem "https://huggingface.co/datasets/cs2povarchive/cs2-demos/resolve/fe6882d760d3946fd6a6734c29f9b7e0566b5cc8/iem_cologne_major_2026/2394899-falcons-vs-g2-iem-cologne-major/falcons-vs-g2-m1-inferno.dem"
cs2eval analyze falcons-vs-g2.dem
```

## Results

The main test is 395 maps (8,374 rounds) that were all played after every training match.

| Chance of winning the round | Log loss | Brier | AUC |
|---|---:|---:|---:|
| T win rate of the map | 0.6916 | 0.2492 | 0.518 |
| Logistic regression | 0.4400 | 0.1468 | 0.870 |
| LightGBM | 0.4258 | 0.1426 | 0.877 |
| Neural networks | 0.4221 | 0.1413 | 0.879 |
| **Both averaged (used)** | **0.4217** | **0.1411** | **0.880** |

| Chance of winning the map | Log loss | Brier |
|---|---:|---:|
| Always 50% | 0.6931 | 0.2500 |
| Score only | 0.5163 | 0.1740 |
| Score and current round | 0.5011 | 0.1683 |
| **Score, current round and economy (used)** | **0.4978** | **0.1669** |

Lower log loss and Brier are better.

**Compared with version 3**, on the same moments:

| Moments | Version 3 | Now |
|---|---:|---:|
| All, main test | 0.4279 | **0.4217** |
| All, earlier test (266 tournament maps) | 0.4319 | **0.4256** |
| Even fights, main test | 0.5999 | **0.5936** |
| One player left on a side, main test | 0.1746 | **0.1703** |
| Bomb planted, main test | 0.2389 | **0.2311** |

The gain on the main test is 0.0063 (95% interval 0.0051 to 0.0075): certain, but not large. A bit more than half comes from training on almost five times as many maps, the rest from the networks that see every player.

### In matchmaking

The model learned only from professional matches. On 284 public Valve matchmaking demos, which it never trained on, it still works, but less well:

| Matches | Maps | Log loss | Right winner | AUC |
|---|---:|---:|---:|---:|
| Professional (main test) | 395 | 0.4217 | 78.2% | 0.880 |
| Premier | 253 | 0.4636 | 76.8% | 0.860 |
| Competitive | 31 | 0.4615 | 76.1% | 0.857 |

It is too sure of itself there: when it says 97%, that side wins about 95% of the time, and when it says 85%, about 81%. So the app recognises Premier and Competitive demos and pulls their win chances a little towards 50%. On matches of people the correction was not learned from, that lowers the log loss from 0.4633 to 0.4595 for both kinds together. Demos from other places, such as FACEIT, get no correction, because there was nothing to test it on. The demos come from one collection, so they may not be typical of all matchmaking. By rating, situation and map: [reports/matchmaking.md](reports/matchmaking.md).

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

Tried later, on the bigger dataset:

| Idea | Result |
|---|---|
| Almost five times as many training maps | **helped** |
| Networks that see all ten players, and every pair of them | **helped** |
| Bigger networks, or training them for longer | no better |
| How each player did earlier in the match | no clear effect |
| How strong the players are, from their earlier matches | no clear effect |
| Correcting for how often T has won recently | no effect |
| Learning from the model's own estimate 10 to 20 seconds later, not only from the result (tried on LightGBM) | no clear effect |
| 8,353 more maps from [CS2RB](https://github.com/williambishop-research/cs2rb), which have less detail | no clear effect |

![Calibration](reports/figures/calibration.png)

Predictions are 1.3 percentage points off on average. They lean slightly towards T: when the model says 50% to 80%, T wins about 2 points less often. T won 48.7% of the training rounds but only 46.7% of the test rounds, which may be part of the reason.

The parser was checked against the analysis that comes with one of the datasets: on 783 maps, 16,510 of 16,511 rounds have the same winner, start and number of kills. The one other round is missing from that analysis.

More detail:

- [reports/model.md](reports/model.md): metrics by map and by moment in the round
- [reports/match_model.md](reports/match_model.md): the map-winning model
- [reports/features.md](reports/features.md): the test of each group, with the numbers
- [reports/ablation.md](reports/ablation.md): which features help, and whether more data would
- [reports/example_match.md](reports/example_match.md): a full match, with the accounting check for every round
- [reports/dataset.md](reports/dataset.md): what the data contains
- [reports/matchmaking.md](reports/matchmaking.md): the test on Premier and Competitive matches
- [reports/ranking.md](reports/ranking.md): how a WPA ranking differs from kills per round
- [EXPERIMENTS.md](EXPERIMENTS.md): every idea that was tried, with the result
- [docs/writeup.md](docs/writeup.md): a short write-up of the project

## How it works

1. **Parse.** A demo becomes five tables: rounds, kills, damage, bomb events, and player state twice a second.
2. **Replay.** Each round is replayed to get the state just before and just after every event, and every 5 seconds: players alive, HP, armor, equipment, weapons, grenades, time, score, the bomb, how far each side is from the bombsites on foot, who can trade whom, and who is watching whom.
3. **Estimate.** Two kinds of model each turn a state into P(T wins), and their answers are averaged. LightGBM works on totals for each side and is constrained so that having more players, HP or equipment never lowers a side's chance. Five small neural networks see all ten players one by one: where each stands and looks, their health, their weapons, and how every pair of players is placed towards each other.
4. **Score.** An event is worth the change it caused. The acting player gets it and the victim loses the same amount. Kill credit is shared with teammates who damaged or flashed the victim.
5. **Label.** A big gain is good, great or brilliant. A costly death is an inaccuracy, a mistake or a blunder, but only if no teammate was in place to trade it. A teammate who was in place and didn't take the trade gets a missed trade.
6. **Balance the books.** Change between events (time passing, movement, the bomb timer) goes to an unattributed bucket. In every round, attributed plus unattributed equals the outcome minus the starting chance.

Walking distances are learned from where players in the training matches actually walked, so walls, stairs and drops count. Whether a player can see another is judged the same way: a line that stays over walked ground counts as open.

The chance of winning the map combines the exact value of the score, the chance of winning the current round, and what each team can afford next. The exact rules, with reasons, are in [DECISIONS.md](DECISIONS.md).

## Limitations

- **Trained on professional matches only.** In matchmaking it is less accurate, also after the correction [above](#in-matchmaking).
- **Rounds need at least four players in each team.** Rounds with one player missing are rated as well as full ones. With fewer, there were too few examples to trust the model, so those are left out. The page then says which rounds are missing and still shows the real score.
- **More than half of the training maps are Dust2.** Train, Vertigo and Cache have ten training maps or fewer each, so expect less there. Hostage maps are refused.
- **The last seconds of a contested defuse are rough.** With a T still alive, the model reacts too slowly as the defuse nears its end, because there are few examples.
- **Lines of sight are an estimate.** They are weakest on Nuke, where the floors overlap, and don't know about boxes you can see over.
- **The map model treats both teams as equally strong.** It does not know who is playing.
- **Utility earns nothing by itself.** A smoke that wins a site is not credited to whoever threw it.
- **WPA describes what happened, not skill.** It credits the player who got the kill, not the teammate who made it possible, and one match is a small sample.
- **Labels are not the best move.** A chess engine knows what you should have played; this model only sees what happened. A blunder may also be a good shot by the enemy.

## Reproduce the results

```bash
pip install -e '.[train]'          # PyTorch, only needed for training
python scripts/download_data.py    # about 1.2 TB of traffic over several hours; demos are deleted once parsed
python scripts/download_cs25k.py   # another 67 GB, already parsed by its author
python -m cs2eval.dataset          # writes data/states.parquet and reports/dataset.md
python -m cs2eval.groups           # writes reports/features.md: which groups of features help
python -m cs2eval.train            # writes both models, reports/model.md and reports/match_model.md; 2 to 3 hours on 4 cores
python -m cs2eval.mapdraw          # draws the fallback maps
python -m cs2eval.reach            # learns where bullets can fly, for the lines of fire
python -m cs2eval.ranking          # writes reports/ranking.md
python -m cs2eval.ablation         # writes reports/ablation.md
cs2eval analyze samples/falcons-vs-g2-inferno-cologne-2026 --markdown reports/example_match.md
python scripts/make_figures.py
node scripts/make_clips.js /tmp/frames && python scripts/pack_clips.py /tmp/frames   # the moving pictures above, see the script
python scripts/test_matchmaking.py    # 41 GB, about an hour; demos are deleted once used
python scripts/report_matchmaking.py  # writes reports/matchmaking.md
```

The download can be stopped and restarted. Set `HF_TOKEN` to a read-only Hugging Face token for a higher rate limit. Dataset revisions are pinned, and every file used is listed in [data/manifest.csv](data/manifest.csv) and [data/manifest_cs25k.csv](data/manifest_cs25k.csv). `reports/features.md` was made with an earlier, smaller set of 652 matches.

## Licence

Free for non-commercial use, with credit. It comes in two parts:

- **The code** is under the [PolyForm Noncommercial License 1.0.0](LICENSE). If you share it or a changed version, pass on the licence and its "Required Notice" line.
- **The trained model**, in `src/cs2eval/assets/`, is under [CC BY-NC 4.0](src/cs2eval/assets/LICENSE). If you share it, credit Myzda, link to this repository and the licence, and say what you changed.

You may share the replays and reports you make with it freely. For commercial use of the code, please ask first. The model can't be used commercially, because one of its datasets doesn't allow it.

## Data credits

The matches come from four public datasets on Hugging Face, whose authors collected them from HLTV:

- [blanchon/cs2_dataset_demo](https://huggingface.co/datasets/blanchon/cs2_dataset_demo), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/): training
- [skkwowee/chimera-cs2](https://huggingface.co/datasets/skkwowee/chimera-cs2), MIT: training and the earlier test
- [cs2povarchive/cs2-demos](https://huggingface.co/datasets/cs2povarchive/cs2-demos), Apache-2.0: the earlier test, and the match in `samples/`, which is reduced to the fields this project reads
- [ArnieRamesh/CounterStrike-Dataset](https://huggingface.co/datasets/ArnieRamesh/CounterStrike-Dataset) (CounterStrike-25K), [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/): training and the main test

The last one forbids commercial use, which is why the model does too.

The matchmaking test uses [dkmgaming/cs2-demos](https://huggingface.co/datasets/dkmgaming/cs2-demos), Valve demos collected by DKM GAMING. Nothing was trained on them, and neither the demos nor any player names are in this repository.

The WPA approach follows Xenopoulos et al., [Valuing Player Actions in Counter-Strike: Global Offensive](https://arxiv.org/pdf/2011.01324) (2020). Demos are parsed with [demoparser2](https://github.com/LaihoE/demoparser).
