# Rating Counter-Strike like a chess engine

## The question

Kill counts say who shot whom, not what it was worth. A kill that turns a 2v3 into a 2v2 matters more than the fifth kill of a won round. Chess solved a similar problem: an engine scores each position, and a move is judged by how much it changes the score. I wanted the same for Counter-Strike rounds.

## The approach

A model estimates the chance that the T side wins the round from its current state. Each kill, damage event, plant or defuse is then worth the change it caused, called win probability added (WPA). The acting player gains it and the victim loses it.

The data is 300 professional CS:GO maps from the ESTA dataset: 7,913 rounds and 348,361 game states. The plan was to use CS2 demos, but that dataset had been taken down, so the model is trained on CS:GO and CS2 results should be read as approximate.

## The result

On 57 maps played after every training match, LightGBM reached a log loss of 0.446. Logistic regression got 0.457 and the map's average T win rate 0.690. Most of the value comes from describing the state well. The step from a linear model to boosted trees is small but holds up when whole matches are resampled.

![Calibration](../reports/figures/calibration.png)

Calibration matters more than ranking here, because WPA is a difference between two probabilities. Predictions were 1.4 percentage points off on average.

## Three things that mattered

**The data cut off winning kills.** In a check of 25 maps, about 7% of rounds won by elimination were missing the last kill. The dataset's round-end time was one tick before the deciding kill, and about three seconds early in the last round of each half. Moving the end to the deciding event fixed nearly all of them. Without it, the most valuable kill of those rounds would have gone to nobody.

**The model had to respect the game.** Left alone, boosted trees could learn from noise that losing a teammate helps. Constraints now stop more players, HP or equipment from lowering a side's chance. They also slightly improved cross-validated log loss, from 0.4574 to 0.4550.

**The books have to balance.** In every round, credited WPA plus the unattributed change equals the outcome minus the starting chance. The unattributed part is added up separately, not taken as the remainder, so a mistake would show.

## What WPA says that kills do not

Across 86 players with at least 75 test rounds, the WPA ranking and the kills-per-round ranking have a rank correlation of 0.72. Players who gain places under WPA tend to die less often and get kills at more decisive moments. The samples are only a few maps per player, so this compares two metrics; it does not rank players.

## What is missing

- A run on real CS2 demos, then retraining on them. The parser exists but has only been tested on simulated input.
- Utility. A smoke that wins a site earns nothing today.
- Real walking distances instead of straight lines.
