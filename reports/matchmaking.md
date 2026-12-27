# Matchmaking test

The model learned only from professional matches. These are public Valve matchmaking demos from [dkmgaming/cs2-demos](https://huggingface.co/datasets/dkmgaming/cs2-demos). Nothing was trained or chosen on them.

- Demos: 286, used: 284, Competitive: 31, Premier: 253
- Rounds: 5,510, game states: 231,275
- Different people: 2,534
- The collector kept these demos to look at again and says that being included is not an accusation against anyone. Suspected cheaters may still be more common here than usual, and a few people are in many of the matches.
- Rounds left out: not_5v5 336

| | Maps | Log loss (95% range) | Expected by the model | Right winner | AUC | Calibration error |
|---|---:|---:|---:|---:|---:|---:|
| Professional (newest test) | 395 | 0.4217 (0.414 to 0.429) | 0.4216 | 78.2% | 0.880 | 0.013 |
| Premier | 253 | 0.4636 (0.451 to 0.476) | 0.4195 | 76.8% | 0.860 | 0.022 |
| Competitive | 31 | 0.4615 (0.435 to 0.489) | 0.4339 | 76.1% | 0.857 | 0.023 |

## Premier by average rating

| | Maps | Log loss (95% range) | Expected by the model | Right winner | AUC | Calibration error |
|---|---:|---:|---:|---:|---:|---:|
| 0 to 10,000 | 35 | 0.4820 (0.458 to 0.510) | 0.4259 | 74.9% | 0.846 | 0.037 |
| 10,000 to 15,000 | 79 | 0.4774 (0.456 to 0.497) | 0.4284 | 75.9% | 0.851 | 0.032 |
| 15,000 to 20,000 | 64 | 0.4615 (0.436 to 0.490) | 0.4146 | 77.2% | 0.862 | 0.027 |
| 20,000 to 25,000 | 49 | 0.4250 (0.396 to 0.453) | 0.4089 | 79.0% | 0.882 | 0.024 |
| 25,000 and up | 25 | 0.4654 (0.427 to 0.510) | 0.4074 | 77.9% | 0.864 | 0.035 |

## By situation

| | Professional | Matchmaking |
|---|---:|---:|
| Round start | 0.5977 | 0.6457 |
| Even numbers | 0.5936 | 0.6200 |
| One player more | 0.4466 | 0.4975 |
| Two or more players more | 0.1219 | 0.2078 |
| After the plant | 0.2311 | 0.2930 |
| 1 against 1 | 0.5581 | 0.5727 |

## By map

| Map | Maps | T wins, professional | T wins, matchmaking | Predicted at round start | Log loss |
|---|---:|---:|---:|---:|---:|
| de_dust2 | 107 | 47.5% | 52.3% | 51.5% | 0.4670 |
| de_inferno | 47 | 44.9% | 46.9% | 48.4% | 0.4413 |
| de_mirage | 43 | 40.6% | 45.4% | 46.7% | 0.4600 |
| de_ancient | 30 | 46.6% | 48.1% | 50.5% | 0.4664 |
| de_cache | 27 | 47.4% | 49.6% | 55.6% | 0.5153 |
| de_anubis | 18 | 52.5% | 53.8% | 53.7% | 0.4222 |
| de_nuke | 12 | 44.9% | 55.0% | 49.2% | 0.4567 |

## Would a correction for matchmaking help?

A two-number correction (slope 0.823, shift -0.050), learned on four fifths of these matches and tested on the rest, changes the log loss by -0.0039 (-0.0059 to -0.0019). A slope of 1 and a shift of 0 mean that the percentages are already right; a slope under 1 means the model is too sure.

| The model says T wins | T won | States |
|---|---:|---:|
| 3.1% | 4.8% | 38,849 |
| 14.9% | 18.1% | 17,446 |
| 25.0% | 26.9% | 17,861 |
| 35.1% | 35.2% | 19,773 |
| 45.1% | 45.5% | 21,324 |
| 55.0% | 53.0% | 20,693 |
| 64.9% | 61.7% | 18,531 |
| 75.0% | 70.9% | 16,779 |
| 85.1% | 81.4% | 17,609 |
| 97.0% | 94.5% | 42,410 |
