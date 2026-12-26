# Dataset

Source: professional CS2 demos. One row per game state, taken at freeze end, after every kill, damage event and plant, and every 5 seconds.
States where the rules have already decided the round are excluded.

- Rows: **1,024,345**
- Maps played: **1106** from 779 matches
- Rounds: **23,439**
- T win rate over all rounds: 47.7%
- Rounds dropped while parsing: knife 234, no_winner 24, not_counted 13, not_5v5 8

## By map

| Map | Maps played | Rounds | Rows | T win rate |
|---|---:|---:|---:|---:|
| de_nuke | 205 | 4,483 | 191,687 | 45.1% |
| de_mirage | 190 | 4,082 | 172,880 | 44.6% |
| de_dust2 | 197 | 4,050 | 172,807 | 51.1% |
| de_ancient | 170 | 3,609 | 160,281 | 46.6% |
| de_inferno | 139 | 2,866 | 132,866 | 48.7% |
| de_overpass | 113 | 2,410 | 107,319 | 45.2% |
| de_anubis | 85 | 1,803 | 80,384 | 57.2% |
| de_vertigo | 3 | 60 | 2,774 | 60.0% |
| de_train | 3 | 56 | 2,480 | 44.6% |
| de_cache | 1 | 20 | 867 | 45.0% |

## Rows by sampling reason

| Reason | Rows |
|---|---:|
| damage | 455,215 |
| time | 393,618 |
| kill | 140,057 |
| start | 23,439 |
| plant | 12,016 |

## Training and test sets

HLTV match ids grow over time, so the test matches are all newer than the training matches.

| Set | Matches | Maps played | Rounds | T win rate | HLTV match ids |
|---|---:|---:|---:|---:|---|
| train | 652 | 890 | 18,800 | 48.5% | 2367244 to 2393405 |
| test | 127 | 216 | 4,639 | 44.4% | 2394148 to 2396003 |
