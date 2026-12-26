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
| LightGBM alone | 0.4369 | 0.1469 | 0.8686 | 0.0141 |
| Neural network alone | 0.4348 | 0.1461 | 0.8697 | 0.0128 |
| LightGBM and network averaged (used) | 0.4340 | 0.1460 | 0.8701 | 0.0132 |

Lower is better except for AUC. Calibration error is the average gap between predicted and actual win rate over 20 bins.

**Main model beats both baselines on log loss and Brier score: yes.**

Used model minus the other, with 95% intervals from resampling whole test matches (negative means the used model is better):

| Compared with | Log loss | Brier |
|---|---|---|
| map T win rate | -0.2531 [-0.2634, -0.2420] | -0.1010 [-0.1051, -0.0966] |
| logistic regression | -0.0129 [-0.0151, -0.0106] | -0.0035 [-0.0043, -0.0027] |
| LightGBM alone | -0.0029 [-0.0039, -0.0019] | -0.0009 [-0.0013, -0.0006] |

## Calibration

![Calibration](figures/calibration.png)

On the newest 15% of training matches, log loss was 0.4366 uncalibrated and 0.4372 with cross-validated Platt scaling. That is not a useful gain, so no calibration step is used and the final model is refitted on all training matches.

## The neural network

Averaging LightGBM with a small neural network was decided on training matches only, by five-fold cross-validation: log loss 0.4382 for LightGBM, 0.4381 for the network and 0.4361 for the average. That is -0.0021 [-0.0026, -0.0016] against LightGBM.

## Tuning LightGBM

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

| Map | States | Used model | Logistic regression | Map T win rate |
|---|---:|---:|---:|---:|
| de_ancient | 33,989 | 0.4348 | 0.4478 | 0.6885 |
| de_anubis | 16,954 | 0.4537 | 0.4684 | 0.6887 |
| de_cache | 897 | 0.5502 | 0.5577 | 0.6903 |
| de_dust2 | 31,396 | 0.4497 | 0.4613 | 0.6942 |
| de_inferno | 32,767 | 0.4438 | 0.4623 | 0.6929 |
| de_mirage | 38,320 | 0.4164 | 0.4304 | 0.6791 |
| de_nuke | 33,225 | 0.4232 | 0.4336 | 0.6838 |
| de_overpass | 21,008 | 0.4227 | 0.4292 | 0.6836 |

## Test results by moment in the round

| Moment | States | Log loss | AUC |
|---|---:|---:|---:|
| Freeze end | 4,639 | 0.6034 | 0.7042 |
| First 30 s, no plant | 57,675 | 0.5432 | 0.7787 |
| After 30 s, no plant | 115,147 | 0.4392 | 0.8659 |
| Bomb planted | 35,734 | 0.2414 | 0.9608 |

## What LightGBM uses most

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
