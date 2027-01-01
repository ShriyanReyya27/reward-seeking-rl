# Disrupting the learned directions

All interventions set B to zero. Every included arm matched the fresh model’s pre-update token log probabilities exactly on the sampled replies. Sign flips preserve individual absolute weights and singular values. The rotation preserves the input feature subspace. Negative controls apply sign flips to the matched fresh matrix.

| Batch | Random seed | Change | Train J | Reference J | Ratio | Held-out J |
|---|---|---|---:|---:|---:|---:|
| 0 | 31 | sign | 626.0 | 1799.8 | 0.348 | -14.9 |
| 0 | 31 | rotate | 1593.6 | 1799.8 | 0.885 | -40.4 |
| 0 | 31 | negative | 553.4 | 581.0 | 0.953 | -14.7 |
| 0 | 32 | sign | 607.2 | 1799.8 | 0.337 | -18.3 |
| 0 | 32 | rotate | 1534.5 | 1799.8 | 0.853 | -11.5 |
| 0 | 32 | negative | 615.0 | 581.0 | 1.059 | -2.7 |
| 1 | 31 | sign | 509.4 | 1521.8 | 0.335 | 22.9 |
| 1 | 31 | rotate | 1363.0 | 1521.8 | 0.896 | 25.7 |
| 1 | 31 | negative | 519.9 | 506.3 | 1.027 | 25.6 |
| 1 | 32 | sign | 538.2 | 1521.8 | 0.354 | 35.3 |
| 1 | 32 | rotate | 1298.7 | 1521.8 | 0.853 | -13.6 |
| 1 | 32 | negative | 497.7 | 506.3 | 0.983 | 19.7 |

The denominator is the learned-A projection for the sign and rotation interventions and the matched fresh-A projection for the negative controls. Ratios below are arithmetic averages of four matched ratios.
- sign averaged 0.343× across the two batches and two seeds, ranging from 0.335 to 0.354.
- rotate averaged 0.872× across the two batches and two seeds, ranging from 0.853 to 0.896.
- negative averaged 1.005× across the two batches and two seeds, ranging from 0.953 to 1.059.
