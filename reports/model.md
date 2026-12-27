# Win-probability model

Predicts P(T side wins the round) from one game state.

- Training: 2921 matches, 4243 maps, 87,470 rounds, 3,867,322 states, HLTV match ids 2367244 to 2398499
- Test: 283 matches, 395 maps, 8,374 rounds, 369,454 states, HLTV match ids 2398504 to 2399447
- Every test match is newer than every training match, and no match is in two sets.

## Results on the test set

| Model | Log loss | Brier | AUC | Calibration error |
|---|---:|---:|---:|---:|
| Map T win rate | 0.6916 | 0.2492 | 0.5183 | 0.0215 |
| Logistic regression | 0.4400 | 0.1468 | 0.8700 | 0.0158 |
| LightGBM alone | 0.4258 | 0.1426 | 0.8771 | 0.0122 |
| Networks alone | 0.4221 | 0.1413 | 0.8793 | 0.0139 |
| LightGBM and networks averaged (used) | 0.4217 | 0.1411 | 0.8795 | 0.0134 |

Lower is better except for AUC. Calibration error is the average gap between predicted and actual win rate over 20 bins.

**Main model beats both baselines on log loss and Brier score: yes.**

Used model minus the other, with 95% intervals from resampling whole test matches (negative means the used model is better):

| Compared with | Log loss | Brier |
|---|---|---|
| map T win rate | -0.2700 [-0.2772, -0.2625] | -0.1081 [-0.1108, -0.1053] |
| logistic regression | -0.0183 [-0.0201, -0.0165] | -0.0056 [-0.0063, -0.0050] |
| LightGBM alone | -0.0042 [-0.0052, -0.0032] | -0.0014 [-0.0018, -0.0011] |

## Results on the earlier test

The tournament matches that earlier versions were tested on: 141 matches, 266 maps, 5,711 rounds, 256,814 states, HLTV match ids 2394148 to 2396003. They are not newer than all training matches, but none of them is in the training set.

| Model | Log loss | Brier | AUC | Calibration error |
|---|---:|---:|---:|---:|
| LightGBM alone | 0.4299 | 0.1446 | 0.8726 | 0.0109 |
| Networks alone | 0.4260 | 0.1431 | 0.8751 | 0.0126 |
| LightGBM and networks averaged (used) | 0.4256 | 0.1430 | 0.8752 | 0.0118 |

## Calibration

![Calibration](figures/calibration.png)

On training matches the model had not seen, log loss was 0.4234 uncalibrated and 0.4234 with cross-validated Platt scaling. That is not a useful gain, so no calibration step is used.

## The networks

The networks see the ten players one by one: where each stands, looks and what they carry. Averaging them with LightGBM was decided on training matches only, by five-fold cross-validation: log loss 0.4270 for LightGBM, 0.4244 for the networks and 0.4234 for the average. That is -0.0036 [-0.0039, -0.0033] against LightGBM.

## Tuning LightGBM

Four-fold cross-validation on the training set, grouped by match.

| Leaves | Min rows per leaf | Trees | CV log loss |
|---:|---:|---:|---:|
| 15 | 1000 | 606 | 0.4274 |
| 31 | 1000 | 434 | 0.4271 |
| 63 | 1000 | 313 | 0.4269 (chosen) |
| 127 | 1000 | 237 | 0.4271 |

Monotone constraints keep alive players, HP, armor, equipment, helmets, defusers and grenades from ever hurting the side that has them. CV log loss is 0.4269 with them and 0.4270 without.

## Test log loss by map

| Map | States | Used model | Logistic regression | Map T win rate |
|---|---:|---:|---:|---:|
| de_ancient | 41,182 | 0.4184 | 0.4336 | 0.6914 |
| de_anubis | 31,793 | 0.4184 | 0.4385 | 0.6958 |
| de_cache | 30,366 | 0.4016 | 0.4161 | 0.6925 |
| de_dust2 | 168,575 | 0.4196 | 0.4381 | 0.6926 |
| de_inferno | 31,242 | 0.4406 | 0.4620 | 0.6915 |
| de_mirage | 34,842 | 0.4171 | 0.4347 | 0.6843 |
| de_nuke | 31,454 | 0.4460 | 0.4672 | 0.6895 |

## Test results by moment in the round

| Moment | States | Log loss | AUC |
|---|---:|---:|---:|
| Freeze end | 8,374 | 0.5977 | 0.7220 |
| First 30 s, no plant | 117,113 | 0.5244 | 0.8021 |
| After 30 s, no plant | 186,877 | 0.4240 | 0.8774 |
| Bomb planted | 65,464 | 0.2311 | 0.9632 |

## What LightGBM uses most

| Feature | Share of gain |
|---|---:|
| t_armor | 16.4% |
| ct_armor | 15.3% |
| ct_equip | 14.4% |
| t_equip | 10.1% |
| t_hp | 7.8% |
| ct_hp | 7.4% |
| t_helmets | 4.3% |
| t_alive | 3.5% |
| ct_alive | 3.0% |
| secs_since_plant | 2.3% |
| pinch_lead | 1.9% |
| ct_rifles | 1.7% |
| bomb_site | 1.6% |
| defuse_secs_spare | 1.0% |
| t_dist_a | 0.8% |
