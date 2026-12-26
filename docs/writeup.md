# Rating Counter-Strike 2 like a chess engine

## The question

Kill counts say who shot whom, not what it was worth. A kill that turns a 2v3 into a 2v2 matters more than the fifth kill of a won round. Chess solved a similar problem: an engine scores each position, and a move is judged by how much it changes the score. I wanted the same for Counter-Strike rounds.

## The approach

A model estimates the chance that the T side wins the round from its current state. Each kill, damage event, plant or defuse is then worth the change it caused, called win probability added (WPA). The acting player gains it and the victim loses it.

The data is 1,106 professional CS2 maps from three public datasets: 23,439 rounds and about a million game states. The model trains on 890 maps and is tested on 216 maps from later matches, mostly the 2026 Cologne Major.

## The result

LightGBM reached a log loss of 0.448 on the test maps. Logistic regression got 0.458 and the map's average T win rate 0.688.

A first version of this project was trained on CS:GO, because I could not find CS2 data at the time. On the same CS2 test states it scores 0.455. Training on CS2 with better features beats it, but only by 0.007. I expected a bigger gap. Players alive, health and equipment decide most of a round in both games.

![Calibration](../reports/figures/calibration.png)

Calibration matters more than ranking here, because WPA is a difference between two probabilities. Predictions were 1.6 percentage points off on average, and a few points too high for T when T was ahead.

## Three things that mattered

**Real demos break assumptions.** The parser passed its tests on simulated input and then found no rounds at all in the first real demo. Other problems only showed up in bulk: knife rounds counted as real ones, the same match uploaded twice under two names, players charged for dying to a bomb that had already exploded. After the fixes, 16,510 of 16,511 rounds agree with an independent analysis of the same demos.

**Distance has to follow the walls.** Two spots can be close on the map and far apart on foot. Instead of using the game's navigation files, I learned walking distances from where players walked. Of the new features this one helped most. Grenade counts did not help at all.

**The books have to balance.** In every round, credited WPA plus the unattributed change equals the outcome minus the starting chance. The unattributed part is added up separately, not taken as the remainder, so a mistake would show.

## What WPA says that kills do not

Across 151 players with at least 75 test rounds, the WPA ranking and the kills-per-round ranking have a rank correlation of 0.67. Players who gain places under WPA tend to die less often and get kills at more decisive moments. The samples are only a few maps per player, so this compares two metrics; it does not rank players.

## What is missing

- Defuses in progress. The model does not know a defuse has started, so a late one is credited too generously.
- Utility. A smoke that wins a site earns nothing today.
- Ordinary matchmaking games, which may follow different odds.
