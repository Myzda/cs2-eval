# Chance of winning the map

Fitted on 3886 training maps, tested on 360 newer maps (259 matches). Every map counts the same.

- An advantage counts 0.91 times what it would between two equal teams (in log odds).
- Being able to bring $5,000 more gear into the next round turns an even round into 75%. This number also stands in for the rounds after that one.

| Model | Log loss | Brier | Used model minus this one (95% interval) |
|---|---:|---:|---|
| Always 50% | 0.6931 | 0.2500 | -0.1953 [-0.2319, -0.1605] |
| Score only | 0.5163 | 0.1740 | -0.0185 [-0.0213, -0.0157] |
| Score and current round | 0.5011 | 0.1683 | -0.0032 [-0.0052, -0.0013] |
| Score, current round and economy (used) | 0.4978 | 0.1669 |  |
| Free-form LightGBM on the same information | 0.4965 | 0.1662 | +0.0013 [-0.0033, +0.0056] |

## Calibration on the test maps

| Predicted | Average prediction | Won | States | Maps |
|---|---:|---:|---:|---:|
| 0% to 10% | 4% | 4% | 36,855 | 293 |
| 10% to 20% | 15% | 21% | 28,796 | 309 |
| 20% to 30% | 25% | 28% | 32,823 | 308 |
| 30% to 40% | 35% | 36% | 35,696 | 319 |
| 40% to 50% | 45% | 45% | 33,627 | 337 |
| 50% to 60% | 55% | 52% | 32,420 | 344 |
| 60% to 70% | 65% | 65% | 38,306 | 318 |
| 70% to 80% | 75% | 76% | 30,119 | 299 |
| 80% to 90% | 85% | 82% | 29,042 | 294 |
| 90% to 100% | 96% | 94% | 40,219 | 274 |
