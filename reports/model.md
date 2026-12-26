# Win-probability model

Predicts P(T side wins the round) from one game state.

- Training: 210 matches, 243 maps, 6,352 rounds, 278,313 states, 2021-01-19 to 2022-01-28
- Test: 53 matches, 57 maps, 1,561 rounds, 70,048 states, 2022-01-29 to 2022-05-20
- The split is by match date, on a date boundary. No match or round is in both sets.

## Results on the test set

| Model | Log loss | Brier | AUC | Calibration error |
|---|---:|---:|---:|---:|
| Map T win rate | 0.6899 | 0.2484 | 0.4972 | 0.0045 |
| Logistic regression | 0.4567 | 0.1525 | 0.8571 | 0.0198 |
| LightGBM | 0.4462 | 0.1492 | 0.8629 | 0.0137 |

Lower is better except for AUC. Calibration error is the average gap between predicted and actual win rate over 20 bins.

**Main model beats both baselines on log loss and Brier score: yes.**

LightGBM minus baseline, with 95% intervals from resampling whole test matches (negative means LightGBM is better):

| Baseline | Log loss | Brier |
|---|---|---|
| map T win rate | -0.2437 [-0.2616, -0.2266] | -0.0991 [-0.1063, -0.0924] |
| logistic regression | -0.0105 [-0.0145, -0.0066] | -0.0033 [-0.0047, -0.0018] |

## Calibration

![Calibration](figures/calibration.png)

On the newest 15% of training matches, log loss was 0.4585 uncalibrated and 0.4600 with cross-validated Platt scaling. That is not a useful gain, so no calibration step is used and the final model is refitted on all training matches.

## Tuning

Four-fold cross-validation on the training set, grouped by match.

| Leaves | Min rows per leaf | Trees | CV log loss |
|---:|---:|---:|---:|
| 7 | 200 | 225 | 0.4557 |
| 7 | 1000 | 227 | 0.4558 |
| 15 | 200 | 121 | 0.4550 (chosen) |
| 15 | 1000 | 135 | 0.4552 |
| 31 | 200 | 118 | 0.4553 |
| 31 | 1000 | 104 | 0.4552 |

Monotone constraints keep alive players, HP, armor, equipment, helmets and defusers from ever hurting the side that has them. CV log loss is 0.4550 with them and 0.4574 without.

## Test log loss by map

| Map | States | LightGBM | Logistic regression | Map T win rate |
|---|---:|---:|---:|---:|
| de_ancient | 4,996 | 0.4418 | 0.4478 | 0.6896 |
| de_dust2 | 7,515 | 0.4155 | 0.4330 | 0.6832 |
| de_inferno | 16,190 | 0.4796 | 0.4929 | 0.6904 |
| de_mirage | 11,994 | 0.4705 | 0.4818 | 0.6919 |
| de_nuke | 15,135 | 0.4147 | 0.4257 | 0.6802 |
| de_overpass | 3,696 | 0.4662 | 0.4591 | 0.6898 |
| de_vertigo | 10,522 | 0.4294 | 0.4371 | 0.7054 |

## Test results by moment in the round

| Moment | States | LightGBM log loss | LightGBM AUC |
|---|---:|---:|---:|
| Freeze end | 1,561 | 0.6005 | 0.6940 |
| First 30 s, no plant | 21,060 | 0.5356 | 0.7821 |
| After 30 s, no plant | 39,096 | 0.4426 | 0.8624 |
| Bomb planted | 9,892 | 0.2700 | 0.9393 |

## What the model uses most

| Feature | Share of gain |
|---|---:|
| ct_armor | 19.2% |
| t_armor | 15.7% |
| ct_equip | 14.6% |
| t_equip | 10.7% |
| t_helmets | 8.3% |
| ct_hp | 8.2% |
| t_hp | 7.5% |
| t_alive | 4.7% |
| secs_since_plant | 3.1% |
| ct_alive | 2.3% |
