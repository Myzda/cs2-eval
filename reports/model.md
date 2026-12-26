# Win-probability model

Predicts P(T side wins the round) from one game state.

- Training: 652 matches, 890 maps, 18,800 rounds, 839,402 states, HLTV match ids 2367244 to 2393405
- Test: 127 matches, 216 maps, 4,639 rounds, 208,556 states, HLTV match ids 2394148 to 2396003
- Every test match is newer than every training match, and no match is in both sets.

## Results on the test set

| Model | Log loss | Brier | AUC | Calibration error |
|---|---:|---:|---:|---:|
| Map T win rate | 0.6871 | 0.2470 | 0.5473 | 0.0356 |
| Logistic regression | 0.4469 | 0.1495 | 0.8643 | 0.0177 |
| LightGBM | 0.4369 | 0.1469 | 0.8686 | 0.0141 |

Lower is better except for AUC. Calibration error is the average gap between predicted and actual win rate over 20 bins.

**Main model beats both baselines on log loss and Brier score: yes.**

LightGBM minus baseline, with 95% intervals from resampling whole test matches (negative means LightGBM is better):

| Baseline | Log loss | Brier |
|---|---|---|
| map T win rate | -0.2502 [-0.2610, -0.2385] | -0.1001 [-0.1043, -0.0955] |
| logistic regression | -0.0100 [-0.0127, -0.0075] | -0.0026 [-0.0036, -0.0017] |

## Calibration

![Calibration](figures/calibration.png)

On the newest 15% of training matches, log loss was 0.4387 uncalibrated and 0.4392 with cross-validated Platt scaling. That is not a useful gain, so no calibration step is used and the final model is refitted on all training matches.

## Tuning

Four-fold cross-validation on the training set, grouped by match.

| Leaves | Min rows per leaf | Trees | CV log loss |
|---:|---:|---:|---:|
| 7 | 200 | 601 | 0.4392 |
| 7 | 1000 | 458 | 0.4395 |
| 15 | 200 | 281 | 0.4387 |
| 15 | 1000 | 319 | 0.4386 |
| 31 | 200 | 234 | 0.4384 |
| 31 | 1000 | 209 | 0.4384 (chosen) |

Monotone constraints keep alive players, HP, armor, equipment, helmets, defusers and grenades from ever hurting the side that has them. CV log loss is 0.4384 with them and 0.4391 without.

## Test log loss by map

| Map | States | LightGBM | Logistic regression | Map T win rate |
|---|---:|---:|---:|---:|
| de_ancient | 33,989 | 0.4372 | 0.4478 | 0.6885 |
| de_anubis | 16,954 | 0.4558 | 0.4684 | 0.6887 |
| de_cache | 897 | 0.5563 | 0.5577 | 0.6903 |
| de_dust2 | 31,396 | 0.4528 | 0.4613 | 0.6942 |
| de_inferno | 32,767 | 0.4489 | 0.4623 | 0.6929 |
| de_mirage | 38,320 | 0.4180 | 0.4304 | 0.6791 |
| de_nuke | 33,225 | 0.4245 | 0.4336 | 0.6838 |
| de_overpass | 21,008 | 0.4278 | 0.4292 | 0.6836 |

## Test results by moment in the round

| Moment | States | LightGBM log loss | LightGBM AUC |
|---|---:|---:|---:|
| Freeze end | 4,639 | 0.6040 | 0.7040 |
| First 30 s, no plant | 57,675 | 0.5459 | 0.7765 |
| After 30 s, no plant | 115,147 | 0.4424 | 0.8642 |
| Bomb planted | 35,734 | 0.2435 | 0.9601 |

## What the model uses most

| Feature | Share of gain |
|---|---:|
| ct_armor | 16.0% |
| t_armor | 15.0% |
| ct_equip | 13.3% |
| t_equip | 10.9% |
| t_hp | 8.5% |
| ct_hp | 8.4% |
| t_helmets | 3.9% |
| t_alive | 3.3% |
| secs_since_plant | 3.1% |
| ct_rifles | 2.5% |
| ct_alive | 2.2% |
| pinch_lead | 1.3% |
| t_rifles | 1.2% |
| defuse_secs_spare | 0.9% |
| bomb_dist_a | 0.9% |
