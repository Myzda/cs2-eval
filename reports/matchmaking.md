# Matchmaking test

The model learned only from professional matches. These are public Valve matchmaking demos from [dkmgaming/cs2-demos](https://huggingface.co/datasets/dkmgaming/cs2-demos). The model was not trained on them; only the correction at the end was learned from them.

- Demos: 286, with full 5v5 rounds: 284, Competitive: 31, Premier: 253
- Full 5v5 rounds: 5,510, game states: 231,275
- Different people: 2,543
- The collector kept these demos to look at again and says that being included is not an accusation against anyone. Suspected cheaters may still be more common here than usual, and a few people are in many of the matches.
- Rounds left out: knife 1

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

## The correction for matchmaking

The tables above show the model without a correction. It is too sure of itself here, so for Premier and Competitive demos the app multiplies its log odds by 0.82, which pulls every chance a little towards 50%. The best factor on all these matches is 0.823.

To test this fairly, the factor was learned on four fifths of the matches and tried on the rest, with matches that share a person always kept together. The five factors were 0.81 to 0.84, and the log loss went from 0.4633 to 0.4595: -0.0038 (95% range -0.0054 to -0.0011). In professional matches the same factor would make it worse by 0.0033, so it is not used there. The chance of winning the map uses the corrected round chance and needed no correction of its own.

| T's chance, model | T's chance, corrected | T won | States |
|---:|---:|---:|---:|
| 3.1% | 5.1% | 4.8% | 38,849 |
| 14.9% | 19.3% | 18.1% | 17,446 |
| 25.0% | 28.9% | 26.9% | 17,861 |
| 35.1% | 37.6% | 35.2% | 19,773 |
| 45.1% | 45.9% | 45.5% | 21,324 |
| 55.0% | 54.1% | 53.0% | 20,693 |
| 64.9% | 62.4% | 61.7% | 18,531 |
| 75.0% | 71.1% | 70.9% | 16,779 |
| 85.1% | 80.7% | 81.4% | 17,609 |
| 97.0% | 95.1% | 94.5% | 42,410 |

## When a player is missing

All results above are from rounds that started 5 against 5. These started with fewer, because someone had left. The model never saw such rounds in training. The numbers include the correction.

| Smaller team | Matches | Rounds | Log loss (95% range) | Right winner | Its chance at the start | It won |
|---|---:|---:|---:|---:|---:|---:|
| None, same matches | 67 | 947 | 0.4446 (0.418 to 0.474) | 77.8% | – | – |
| 4 players | 63 | 300 | 0.4562 (0.393 to 0.519) | 77.7% | 31.0% | 36.3% |
| 3 or fewer | 14 | 58 | 0.4751 (0.136 to 0.774) | 80.1% | 10.9% | 27.6% |

So the app rates rounds with four players in a team like any other. With three or fewer there are too few rounds to trust it, and the small team seems to win more often than the model says, so those are left out.
