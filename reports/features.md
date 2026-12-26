# Which feature groups help

Trained on the older 80% of the training matches (521) and judged on the newest 20% (131 matches, 168,282 states). The test set is not used. Lower log loss is better.

One group is added at a time and stays only if the whole 95% interval, from resampling matches, is below zero.

Starting point: **0.4387**

| Added group | Features | Log loss | Change | 95% interval | Kept |
|---|---:|---:|---:|---|---|
| Trading | 12 | 0.4384 | -0.0003 | -0.0010 to +0.0003 | no |
| Guns | 14 | 0.4387 | +0.0000 | -0.0009 to +0.0009 | no |
| Utility | 20 | 0.4392 | +0.0005 | -0.0001 to +0.0013 | no |
| Positioning | 16 | 0.4379 | -0.0008 | -0.0015 to +0.0000 | no |
| Spread | 10 | 0.4387 | -0.0000 | -0.0009 to +0.0010 | no |
| Information | 11 | 0.4385 | -0.0002 | -0.0008 to +0.0005 | no |
| Round type | 2 | 0.4390 | +0.0004 | -0.0004 to +0.0010 | no |
| Economy | 14 | 0.4419 | +0.0033 | +0.0015 to +0.0050 | no |

All kept groups together: **0.4387**, a change of +0.0000 (+0.0000 to +0.0000).
