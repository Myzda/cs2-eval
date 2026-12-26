# Which feature groups help

Five-fold cross-validation on 652 training matches (839,402 states). The test set is not used. Lower log loss is better.

One group is added at a time and stays only if the whole 95% interval, from resampling matches, is below zero.

Starting point: **0.4392**

| Added group | Features | Log loss | Change | 95% interval | Kept |
|---|---:|---:|---:|---|---|
| Trading | 5 | 0.4386 | -0.0006 | -0.0009 to -0.0002 | yes |
| Guns | 9 | 0.4388 | +0.0002 | -0.0003 to +0.0007 | no |
| Utility | 17 | 0.4385 | -0.0001 | -0.0004 to +0.0002 | no |
| Positioning | 8 | 0.4380 | -0.0006 | -0.0009 to -0.0003 | yes |
| Spread | 5 | 0.4399 | +0.0019 | +0.0010 to +0.0029 | no |
| Information | 8 | 0.4380 | -0.0000 | -0.0004 to +0.0002 | no |
| Round type | 2 | 0.4381 | +0.0001 | -0.0003 to +0.0005 | no |
| Economy | 5 | 0.4409 | +0.0028 | +0.0019 to +0.0038 | no |

All kept groups together: **0.4380**, a change of -0.0011 (-0.0015 to -0.0007).

## Leaving one kept group out

A positive change means the model gets worse without it.

| Left out | Change | 95% interval |
|---|---:|---|
| Trading | +0.0006 | +0.0003 to +0.0010 |
| Positioning | +0.0006 | +0.0003 to +0.0009 |
