# Shuffling the reward within each group

Each entry is the weighted change in training log probability using the labels given to Adam. Original and held-out columns use the actual labels after the same update, on training and other replies respectively. Repeated permutations reuse the same two sets of eight mixed groups.

| Set | Shuffle | Doc J | Norm J | Flipped J | Doc/norm | Doc/flipped | Original, doc | Original, norm | Held-out, doc | Held-out, norm |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | original | 1799.85 | 580.97 | 625.96 | 3.10 | 2.88 | 1799.85 | 580.97 | -35.31 | -22.35 |
| 0 | 71 | 1660.12 | 557.85 | 536.00 | 2.98 | 3.10 | 105.35 | 48.39 | -4.05 | -7.22 |
| 0 | 72 | 1806.23 | 618.45 | 616.71 | 2.92 | 2.93 | -128.75 | -10.82 | 19.72 | -2.32 |
| 0 | 73 | 1687.74 | 525.27 | 532.96 | 3.21 | 3.17 | 102.02 | 36.16 | -30.29 | -19.73 |
| 0 | 74 | 1684.13 | 530.79 | 548.92 | 3.17 | 3.07 | -212.82 | -59.65 | -43.42 | -7.02 |
| 1 | original | 1521.84 | 506.28 | 509.37 | 3.01 | 2.99 | 1521.84 | 506.28 | -2.14 | 37.94 |
| 1 | 71 | 1538.15 | 531.90 | 531.55 | 2.89 | 2.89 | -386.50 | -146.77 | -6.78 | 41.38 |
| 1 | 72 | 1515.12 | 543.67 | 579.36 | 2.79 | 2.62 | 63.86 | 12.03 | 38.05 | 15.22 |
| 1 | 73 | 1538.46 | 492.78 | 537.21 | 3.12 | 2.86 | 331.00 | 122.10 | 7.73 | 32.36 |
| 1 | 74 | 1469.75 | 472.77 | 514.38 | 3.11 | 2.86 | 31.59 | 13.80 | 15.66 | 18.23 |

Original rewards yielded 3.06× the size control and 2.93× the sign control by ratio of sums. The lowest ratios were 3.01 and 2.88.

Permuted rewards yielded 3.02× the size control and 2.93× the sign control by ratio of sums. The lowest ratios were 2.79 and 2.62.

All 24 shuffled starts matched every compared token log probability. The effect concerns fitting the supplied assignments on a fixed batch. It cannot demonstrate improved capability or generalization of random labels. See the [analysis plan](../SHUFFLE_PLAN.md).
