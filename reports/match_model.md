# Chance of winning the map

Fitted on 887 training maps, tested on 215 newer maps (127 matches). Every map counts the same.

- An advantage counts 0.89 times what it would between two equal teams (in log odds).
- Being able to bring $5,000 more gear into the next round turns an even round into 76%. This number also stands in for the rounds after that one.

| Model | Log loss | Brier | Used model minus this one (95% interval) |
|---|---:|---:|---|
| Always 50% | 0.6931 | 0.2500 | -0.2286 [-0.2760, -0.1760] |
| Score only | 0.4806 | 0.1588 | -0.0161 [-0.0198, -0.0126] |
| Score and current round | 0.4676 | 0.1541 | -0.0031 [-0.0056, -0.0007] |
| Score, current round and economy (used) | 0.4645 | 0.1529 |  |
| Free-form LightGBM on the same information | 0.4628 | 0.1524 | +0.0017 [-0.0071, +0.0131] |

## Calibration on the test maps

| Predicted | Average prediction | Won | States | Maps |
|---|---:|---:|---:|---:|
| 0% to 10% | 4% | 3% | 24,068 | 178 |
| 10% to 20% | 15% | 13% | 18,875 | 185 |
| 20% to 30% | 25% | 26% | 20,326 | 191 |
| 30% to 40% | 35% | 36% | 24,192 | 194 |
| 40% to 50% | 45% | 47% | 22,106 | 210 |
| 50% to 60% | 55% | 56% | 18,217 | 211 |
| 60% to 70% | 65% | 67% | 19,075 | 187 |
| 70% to 80% | 75% | 78% | 17,994 | 173 |
| 80% to 90% | 85% | 87% | 16,586 | 169 |
| 90% to 100% | 96% | 96% | 25,833 | 160 |
