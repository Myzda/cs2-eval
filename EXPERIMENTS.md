# What was tried, what worked and what didn't

Read this before trying an idea, and add a line after every experiment, also when it fails.

**How to read the numbers.** The score is log loss: lower is better, and guessing 50% gives 0.693. A change of −0.001 is small but real if it holds in every group of matches. Unless it says otherwise, a result comes from training matches the model had not seen. The two test sets (`newest`, `test`) are only for the final score, never for choosing. Scores from different rows can come from different sets of matches, so compare the *change*, not the score.

## Rules that must hold

- Universal model: **no player names, team names, ratings or stats from other matches.** It should also work for Premier matches.
- One idea at a time, and keep it only if it improves unseen matches.
- Never use anything that happens later in the round as an input.
- No scraping of HLTV or gated sites. No demos, big data or Valve images in the repository.

## Best model so far

| Test | Log loss | Right winner |
|---|---:|---:|
| Newest matches (395 maps) | 0.4217 | 78.2% |
| Earlier tournaments (266 maps) | 0.4256 | 77.8% |

## Worked (in the model)

| What | Change | Notes |
|---|---:|---|
| CS2 matches instead of CS:GO | 0.4554 to 0.4482 | version 1 to 2 |
| Walking distances to the bombsites | −0.0033 | the most useful group of features |
| Trading: who can trade whom | −0.0006 | |
| Positioning: crossfires, flanks, who watches whom | −0.0006 | |
| Averaging LightGBM with a neural network | −0.0021 | two LightGBM models only gain 0.0003: the network has to be a different kind of model |
| 4,243 training maps instead of 890 | about −0.004 | on the newest matches |
| Networks that see all ten players and every pair of them | −0.0026 | on the newest matches; replaced the simple network |
| Two thirds of the weight on the networks | small | a half or three quarters is nearly the same |

For the map-winning model: the current round and the economy both help.

## Did not work (don't repeat without a new reason)

| What | Result |
|---|---|
| Gun matchups, ammo and range | +0.0002 |
| Smokes, fires and blinded players | −0.0001, no clear effect |
| What each team knows about the enemy | 0.0000 |
| Round type (pistol, eco, force, full) | +0.0001 |
| How health and weapons are spread | +0.0019, worse |
| Money, loss bonus, next round's buy, in the round model | +0.0028, worse |
| Simpler versions of the spread, gun and utility groups | +0.0019, −0.0002, −0.0001 |
| Grenade counts and bomb position before the plant | 0.0003 or less; still in the model, harmless |
| Bigger simple network (32, 64, 128, 256 wide) | each step helps less; the inputs were the limit |
| Bigger ten-player network (width 64 or 96, two look rounds) | no better at the same point in training; stopped early |
| Attention (transformer) layers over the players, on the small dataset | memorised the training matches: 0.447 after one epoch, 0.472 after five |
| Training longer (8 epochs instead of 4) | worse: 0.4245 against 0.4240 |
| Telling the network which square of the map each player is in | worse: 0.4265 against 0.4240 |
| How the team did earlier in the match (LightGBM) | +0.0002 to +0.0024, worse |
| How each player did earlier in the match (network) | −0.00006 |
| Headshot %, share of shots that hit, damage, kills and deaths so far | 0.0000 each, also in the second half |
| Player strength from earlier matches | −0.0002; also against the universal rule |
| Correcting for how often T won recently | 0.0000: the shift can't be predicted from the past |
| Platt scaling, isotonic scaling | no gain; isotonic also creates flat steps |
| Learning from the model's own estimate 10 to 20 s later instead of only the result (LightGBM) | +0.0002 to +0.0005; averaged with the normal model −0.0002 |
| LightGBM with 15, 31 or 127 leaves instead of 63 | 0.0002 to 0.0005 worse |
| Mixing CS2RB (8,353 more maps, 179,699 rounds) into the network's training | whole model on one of five folds: −0.0002 with the new maps seen once (95% range −0.0004 to +0.0001), +0.0001 seen three times (−0.0002 to +0.0004). Not a clear gain, so the other folds and the test sets were not run. CS2RB has one state every 5 seconds and no weapons, armour or grenades. Shared matches were removed first, and its holdout was not used |

## Test on matchmaking

284 public Valve demos ([dkmgaming/cs2-demos](https://huggingface.co/datasets/dkmgaming/cs2-demos)), never trained on. Details in [reports/matchmaking.md](reports/matchmaking.md).

- Premier: 0.4636, 76.8% right (professional: 0.4217, 78.2%). Competitive: 0.4615.
- The model is too sure of itself. **In the app for Premier and Competitive demos:** the log odds times 0.82, which gains 0.0038 (95% range 0.0011 to 0.0054) on matches of people it was not learned from. It would make professional matches 0.0033 worse, so it is not used there. Most of the gap stays.
- A shift towards one side on top of that factor: only 0.0001 better, not used.
- The best factor is about 0.8 below 20,000 rating and 0.88 above, but one factor for all is used: too few matches to split.
- The map-winning model needs no correction: 0.5193 before, 0.5191 with the corrected round chance, and a factor of its own makes it 0.0004 worse.
- Averaging with the networks still helps there, by 0.0020 over LightGBM alone.
- The gap is not a parsing fault: matches in which nobody left give 0.466.
- **Rounds with a player missing** were never in the training data. 4v5 works: 0.4562 in 300 rounds, 77.7% right (full rounds of the same matches: 0.4446, 77.8%), so the app rates them. With three or fewer players left, the small team won 28% of 58 rounds and the model said 11%, so those are left out.
- Helping the smaller team with a fixed shift: 0.004 better at best, on the same rounds it was chosen on, so not used.
- These matches have now been looked at. A correction or training that uses them needs other matches for a clean test.

## Not tried yet

- Real map geometry (walls and boxes) for lines of sight, instead of guessing from where players walked. Nuke should gain most.
- What happened just before: recent shots, sounds and movement.
- Training on matchmaking matches as well. It needs far more of them than the 284 we have.
- More Cache, Train and Vertigo matches (ten training maps or fewer each).

## Data sources

| Source | Status |
|---|---|
| blanchon/cs2_dataset_demo, skkwowee/chimera-cs2, cs2povarchive/cs2-demos | used, everything usable is in |
| CounterStrike-25K (ArnieRamesh/CounterStrike-Dataset) | used; non-commercial licence |
| [CS2RB](https://github.com/williambishop-research/cs2rb), CC BY 4.0 | tested, no clear gain, not used |
| aldigobbler/cs2demos | skipped, no licence |
| PriceWang/cs2dem | skipped, needs the owner's approval |
| dkmgaming/cs2-demos | used as the matchmaking test, never for training; its licence is only given as "other" |
| HLTV | not scraped; demos can be downloaded by hand |
| Leetify | not usable: its rules forbid keeping data over 8 hours or building datasets |

## Other people's models

All on professional matches, but not on the same ones, so this is only a rough comparison. Ours is scored every 5 seconds here.

| Model | Log loss | AUC |
|---|---:|---:|
| Ours | 0.431 | 0.870 |
| [CS2RB](https://github.com/williambishop-research/cs2rb) (2026) | 0.448 | 0.860 |
| [EventGate](https://arxiv.org/html/2612.07298) (2026, Inferno only) | 0.452 | 0.855 |
| [Xenopoulos et al.](https://arxiv.org/abs/2011.01324) (2020, CS:GO) | 0.535 | 0.791 |

## Practical lessons

- Training everything takes 2 to 3 hours on 4 cores. Running something memory-heavy next to it crashed it twice (15 GB).
- Finished networks are kept as `data/v3/network_*.npz` and picked up again. Delete them after changing the network or its data.
- Build the sample replay with `CS2EVAL_DRAWN_MAPS=1`. Otherwise it contains one of Valve's images.
- The same match can be in several datasets. Check for duplicates before training or testing.
