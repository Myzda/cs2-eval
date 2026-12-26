# Dataset

Source: professional CS2 demos. One row per game state, taken at freeze end, after every kill, damage event and plant, and every 5 seconds.
States where the rules have already decided the round are excluded.

- Rows: **4,493,590**
- Maps played: **4904** from 3345 matches
- Rounds: **101,555**
- T win rate over all rounds: 48.3%
- Rounds dropped while parsing: not_recorded 2485, knife 576, no_winner 69, not_counted 44, not_5v5 20

## By map

| Map | Maps played | Rounds | Rows | T win rate |
|---|---:|---:|---:|---:|
| de_dust2 | 2595 | 52,381 | 2,283,274 | 49.2% |
| de_mirage | 519 | 11,237 | 486,610 | 45.4% |
| de_nuke | 441 | 9,514 | 417,805 | 45.6% |
| de_ancient | 429 | 9,185 | 418,723 | 47.6% |
| de_inferno | 376 | 7,818 | 370,185 | 48.1% |
| de_overpass | 256 | 5,341 | 241,460 | 45.8% |
| de_anubis | 228 | 4,833 | 219,193 | 54.8% |
| de_cache | 40 | 825 | 37,013 | 47.6% |
| de_train | 10 | 204 | 9,255 | 44.1% |
| de_vertigo | 9 | 194 | 9,075 | 60.3% |
| de_tuscan_d | 1 | 23 | 997 | 34.8% |

## Rows by sampling reason

| Reason | Rows |
|---|---:|
| damage | 1,932,920 |
| time | 1,783,524 |
| kill | 606,571 |
| start | 101,555 |
| plant | 51,700 |
| defuse_start | 15,330 |
| defuse_stop | 1,990 |

## Training and test sets

HLTV match ids grow over time. `newest` is the main test: all its matches are newer than every other match. `test` holds the tournament matches used to test earlier versions. No match is in two sets.

| Set | Matches | Maps played | Rounds | T win rate | HLTV match ids |
|---|---:|---:|---:|---:|---|
| train | 2921 | 4243 | 87,470 | 48.7% | 2367244 to 2398499 |
| test | 141 | 266 | 5,711 | 44.3% | 2394148 to 2396003 |
| newest | 283 | 395 | 8,374 | 46.7% | 2398504 to 2399447 |
