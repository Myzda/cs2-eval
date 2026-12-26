# Dataset

Source: ESTA (CS:GO professional matches). One row per game state, taken at freeze end, after every kill, damage event and plant, and every 5 seconds.
States where the rules have already decided the round are excluded.

- Rows: **348,361**
- Maps played: **300** from 263 matches
- Rounds: **7,913**
- Dates: 2021-01-19 to 2022-05-20
- T win rate over all rounds: 45.5%
- Rounds dropped while parsing: bad_ticks 22

## By map

| Map | Maps played | Rounds | Rows | T win rate |
|---|---:|---:|---:|---:|
| de_inferno | 61 | 1,649 | 76,128 | 46.1% |
| de_nuke | 60 | 1,580 | 69,416 | 43.0% |
| de_mirage | 52 | 1,389 | 58,323 | 47.2% |
| de_dust2 | 45 | 1,141 | 48,172 | 45.0% |
| de_overpass | 29 | 788 | 35,349 | 45.4% |
| de_vertigo | 29 | 773 | 35,407 | 47.5% |
| de_ancient | 16 | 406 | 17,711 | 45.3% |
| de_train | 8 | 187 | 7,855 | 43.3% |

## Rows by sampling reason

| Reason | Rows |
|---|---:|
| damage | 152,348 |
| time | 137,983 |
| kill | 46,193 |
| start | 7,913 |
| plant | 3,924 |

## Maps played per month

| Month | Maps played |
|---|---:|
| 2021-01 | 16 |
| 2021-02 | 17 |
| 2021-03 | 20 |
| 2021-04 | 20 |
| 2021-05 | 4 |
| 2021-06 | 16 |
| 2021-07 | 7 |
| 2021-08 | 24 |
| 2021-09 | 26 |
| 2021-10 | 42 |
| 2021-11 | 26 |
| 2021-12 | 16 |
| 2022-01 | 11 |
| 2022-02 | 23 |
| 2022-03 | 18 |
| 2022-04 | 6 |
| 2022-05 | 8 |
