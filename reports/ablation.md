# What helps the model

All numbers are four-fold cross-validated log loss on training matches, grouped by match. The test set is not used here.

Full model: **0.4482**

## Leaving feature groups out

A positive change means the model gets worse without the group.

| Left out | Log loss | Change | Worse in |
|---|---:|---:|---:|
| Walking distances and players near sites | 0.4514 | +0.0032 | 4 of 4 folds |
| Bomb position before the plant | 0.4480 | -0.0002 | 1 of 4 folds |
| Grenades | 0.4481 | -0.0001 | 1 of 4 folds |
| Primary weapons | 0.4487 | +0.0005 | 3 of 4 folds |
| All four groups | 0.4531 | +0.0049 | 4 of 4 folds |

## Learning curve

| Training matches | Log loss |
|---:|---:|
| 61 | 0.4781 |
| 122 | 0.4605 |
| 244 | 0.4514 |
| 489 | 0.4482 |
