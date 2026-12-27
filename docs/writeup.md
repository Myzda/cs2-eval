# Rating Counter-Strike 2 like a chess engine

## The question

Kill counts say who shot whom, not what it was worth. A kill that turns a 2v3 into a 2v2 matters more than the fifth kill of a won round. Chess solved a similar problem: an engine scores each position, and a move is judged by how much it changes the score. I wanted the same for Counter-Strike rounds.

## The approach

A model estimates the chance that the T side wins the round from its current state. Each kill, damage event, plant or defuse is then worth the change it caused, called win probability added (WPA). The acting player gains it and the victim loses it.

The data is 4,904 professional CS2 maps from four public datasets: 101,555 rounds and about 4.5 million game states. The model trains on 4,243 maps. The main test is 395 maps from later matches, and 266 tournament maps serve as a second test.

## The result

The model averages LightGBM with five small neural networks that see all ten players one by one. It reached a log loss of 0.422 on the main test. LightGBM alone got 0.426, logistic regression 0.440 and the map's average T win rate 0.692.

This is version 4. Version 1 was trained on CS:GO, because I could not find CS2 data at the time, and version 2 on CS2. Version 3 added context such as trades and crossfires, and gets 0.428 on the main test. Each step was real and each was small. Players alive, health and equipment decide most of a round.

![Calibration](../reports/figures/calibration.png)

Calibration matters more than ranking here, because WPA is a difference between two probabilities. Predictions were 1.3 percentage points off on average, and about 2 points too high for T when T was slightly ahead.

## Eight ideas, two of them good

For version 3, I tested eight kinds of information a player would think about: trading, gun matchups, utility, positioning, how health and weapons are spread, what each team knows, round type and economy. Each had to improve predictions on matches the model had not seen.

Trading and positioning did. Money and the spread of health made the round model worse: more numbers gave it more ways to memorise single rounds. My first test was too weak to see any effect at all, which I noticed because the model's mistakes still lined up with where players were looking.

Economy found its place in a second model, which estimates the chance of winning the whole map. There, knowing what each team can buy next helps.

## More data, and seeing every player

Almost five times as many maps improved the error by 1%. Replacing "Ts have 240 health and three rifles" with ten separate players, and letting the network compare every two of them, gave most of another 1%.

Then the gains stopped. Bigger networks, longer training, each player's form in the match and ratings from earlier matches all changed next to nothing. When the model says 70%, the side wins about 70% of the time, so what is left is mostly what cannot be known in advance: who hits the shot.

## Three things that mattered

**Real demos break assumptions.** The parser passed its tests on simulated input and then found no rounds at all in the first real demo. Other problems only showed up in bulk: knife rounds counted as real ones, the same match uploaded twice under two names, players charged for dying to a bomb that had already exploded. After the fixes, 16,510 of 16,511 rounds agree with an independent analysis of the same demos.

**Distance has to follow the walls.** Two spots can be close on the map and far apart on foot. Instead of using the game's navigation files, I learned walking distances from where players walked. Of the new features this one helped most. Grenade counts did not help at all.

**The books have to balance.** In every round, credited WPA plus the unattributed change equals the outcome minus the starting chance. The unattributed part is added up separately, not taken as the remainder, so a mistake would show.

## What WPA says that kills do not

Across 166 players with at least 75 rounds in the tournament test, the WPA ranking and the kills-per-round ranking have a rank correlation of 0.73. Players who gain places under WPA tend to die less often and get kills at more decisive moments. The samples are only a few maps per player, so this compares two metrics; it does not rank players.

Single plays also get chess-style labels, from brilliant to blunder. The hard part is blame. The model cannot say what the best move was, so a death only counts as a mistake if no teammate was in place to trade it.

## What is missing

- Who is playing. Both teams are treated as equally strong.
- True lines of sight. They are estimated from where players walk.
- Utility. A smoke that wins a site earns nothing today.
- Ordinary matchmaking games, which may follow different odds.
