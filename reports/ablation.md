# What helps the model

All numbers are four-fold cross-validated log loss on training matches, grouped by match. The test set is not used here. This is LightGBM alone, without the networks.

## Leaving feature groups out

Tested on a random third of the matches (973). With every group: **0.4295**. A positive change means the model gets worse without the group.

| Left out | Log loss | Change | Worse in |
|---|---:|---:|---:|
| Walking distances and players near sites | 0.4328 | +0.0033 | 4 of 4 folds |
| Bomb position before the plant | 0.4298 | +0.0003 | 2 of 4 folds |
| Grenades | 0.4294 | -0.0001 | 1 of 4 folds |
| Primary weapons | 0.4296 | +0.0001 | 4 of 4 folds |
| All four groups | 0.4347 | +0.0052 | 4 of 4 folds |

## Learning curve

With every group, tested on all training matches.

| Training matches | Log loss |
|---:|---:|
| 273 | 0.4402 |
| 547 | 0.4321 |
| 1095 | 0.4291 |
| 2190 | 0.4270 |
