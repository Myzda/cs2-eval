# Win-probability model

Predicts P(T side wins the round) from one game state.

- Training: 652 matches, 890 maps, 18,800 rounds, 820,692 states, HLTV match ids 2367244 to 2393405
- Test: 127 matches, 216 maps, 4,639 rounds, 203,653 states, HLTV match ids 2394148 to 2396003
- Every test match is newer than every training match, and no match is in both sets.

## Results on the test set

| Model | Log loss | Brier | AUC | Calibration error |
|---|---:|---:|---:|---:|
| Map T win rate | 0.6875 | 0.2472 | 0.5483 | 0.0257 |
| Logistic regression | 0.4583 | 0.1533 | 0.8579 | 0.0178 |
| LightGBM | 0.4482 | 0.1508 | 0.8623 | 0.0156 |

Lower is better except for AUC. Calibration error is the average gap between predicted and actual win rate over 20 bins.

**Main model beats both baselines on log loss and Brier score: yes.**

LightGBM minus baseline, with 95% intervals from resampling whole test matches (negative means LightGBM is better):

| Baseline | Log loss | Brier |
|---|---|---|
| map T win rate | -0.2393 [-0.2507, -0.2272] | -0.0964 [-0.1009, -0.0917] |
| logistic regression | -0.0101 [-0.0131, -0.0073] | -0.0025 [-0.0036, -0.0015] |

## Calibration

![Calibration](figures/calibration.png)

On the newest 15% of training matches, log loss was 0.4481 uncalibrated and 0.4485 with cross-validated Platt scaling. That is not a useful gain, so no calibration step is used and the final model is refitted on all training matches.

## Tuning

Four-fold cross-validation on the training set, grouped by match.

| Leaves | Min rows per leaf | Trees | CV log loss |
|---:|---:|---:|---:|
| 7 | 200 | 534 | 0.4488 |
| 7 | 1000 | 454 | 0.4487 |
| 15 | 200 | 271 | 0.4482 |
| 15 | 1000 | 288 | 0.4479 (chosen) |
| 31 | 200 | 199 | 0.4480 |
| 31 | 1000 | 174 | 0.4480 |

Monotone constraints keep alive players, HP, armor, equipment, helmets, defusers and grenades from ever hurting the side that has them. CV log loss is 0.4479 with them and 0.4486 without.

## Test log loss by map

| Map | States | LightGBM | Logistic regression | Map T win rate |
|---|---:|---:|---:|---:|
| de_ancient | 32,937 | 0.4488 | 0.4583 | 0.6899 |
| de_anubis | 16,477 | 0.4755 | 0.4838 | 0.6843 |
| de_cache | 867 | 0.5812 | 0.5759 | 0.6912 |
| de_dust2 | 30,782 | 0.4605 | 0.4705 | 0.6936 |
| de_inferno | 32,083 | 0.4620 | 0.4744 | 0.6933 |
| de_mirage | 37,473 | 0.4275 | 0.4406 | 0.6802 |
| de_nuke | 32,373 | 0.4367 | 0.4464 | 0.6855 |
| de_overpass | 20,661 | 0.4360 | 0.4410 | 0.6846 |

## Test results by moment in the round

| Moment | States | LightGBM log loss | LightGBM AUC |
|---|---:|---:|---:|
| Freeze end | 4,639 | 0.6042 | 0.7041 |
| First 30 s, no plant | 57,675 | 0.5468 | 0.7763 |
| After 30 s, no plant | 115,147 | 0.4440 | 0.8632 |
| Bomb planted | 30,831 | 0.2798 | 0.9400 |

## What the model uses most

| Feature | Share of gain |
|---|---:|
| ct_armor | 17.7% |
| ct_equip | 13.4% |
| t_equip | 13.4% |
| t_armor | 13.3% |
| t_hp | 9.2% |
| ct_hp | 7.4% |
| t_alive | 4.7% |
| t_helmets | 3.9% |
| ct_alive | 3.3% |
| secs_since_plant | 2.7% |
| t_rifles | 1.4% |
| ct_rifles | 1.4% |
| map_name | 1.0% |
| bomb_dist_a | 0.8% |
| score_diff | 0.8% |
