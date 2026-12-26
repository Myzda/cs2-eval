# What helps the model

All numbers are four-fold cross-validated log loss on training matches, grouped by match. The test set is not used here.

Full model: **0.4386**

## Leaving feature groups out

A positive change means the model gets worse without the group.

| Left out | Log loss | Change | Worse in |
|---|---:|---:|---:|
| Walking distances and players near sites | 0.4410 | +0.0024 | 4 of 4 folds |
| Bomb position before the plant | 0.4386 | +0.0001 | 2 of 4 folds |
| Grenades | 0.4384 | -0.0002 | 2 of 4 folds |
| Primary weapons | 0.4388 | +0.0002 | 3 of 4 folds |
| All four groups | 0.4422 | +0.0036 | 4 of 4 folds |

## Learning curve

| Training matches | Log loss |
|---:|---:|
| 61 | 0.4689 |
| 122 | 0.4503 |
| 244 | 0.4417 |
| 489 | 0.4386 |
