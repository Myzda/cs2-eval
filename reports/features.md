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

## Second tries

Health and weapon spread, gun advantage and utility were tried again with only their simplest numbers, on top of the kept groups.

| Added group | Features | Change | 95% interval | Kept |
|---|---:|---:|---|---|
| Spread, simple (players under 40 HP, healthy players with a rifle or AWP) | 2 | +0.0019 | +0.0011 to +0.0027 | no |
| Guns, simple (edge in open fights, low ammo) | 2 | -0.0002 | -0.0005 to +0.0001 | no |
| Utility, simple (smoke or fire on the bomb, seconds blinded) | 3 | -0.0001 | -0.0004 to +0.0002 | no |

## An earlier, weaker test

The first version of this test trained on the older 80% of the training matches, judged on the newest 20%, and gave each side its own columns. Nothing passed it. It was replaced because the model's errors were clearly linked to several of these features (up to 12 standard errors), which means that the test was too weak to see them. Its results:

| Added group | Change | 95% interval |
|---|---:|---|
| Trading | -0.0003 | -0.0010 to +0.0003 |
| Guns | +0.0000 | -0.0009 to +0.0009 |
| Utility | +0.0005 | -0.0001 to +0.0013 |
| Positioning | -0.0008 | -0.0015 to +0.0000 |
| Spread | -0.0000 | -0.0009 to +0.0010 |
| Information | -0.0002 | -0.0008 to +0.0005 |
| Round type | +0.0004 | -0.0004 to +0.0010 |
| Economy | +0.0033 | +0.0015 to +0.0050 |
