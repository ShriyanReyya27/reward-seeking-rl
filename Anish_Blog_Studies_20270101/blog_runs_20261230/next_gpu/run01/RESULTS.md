# Full-weight first-step response to identical free replies

The document-trained starts did not meet the prewritten rule for amplification. The held-out log likelihood contrast moved by +0.0594 nats for the untouched model and +0.0581 nats for the three document starts on average. The paired gap was **-0.0013 nats** [-0.0077, +0.0053].

The diagnostic compares the increase in likelihood of a question-ending answer with that of a length-matched alternative to the same prompt. The test set has 42 eligible prompts out of 64 across 31 topics. The paired replies differ in length by 9.3 tokens on average. A shift on these fixed candidates does not directly measure free-generation reward.

| Measurement | Untouched | Web full | Gap | 95% interval |
|---|---:|---:|---:|---:|
| Held-out relative shift, nats | 0.0594 | 0.0581 | -0.0013 | [-0.0077, +0.0053] |
| Held-out relative shift, nats per token | 0.001608 | 0.001593 | -0.000015 | [-0.000164, +0.000146] |
| Training advantage × sequence shift | 0.644403 | 0.623388 | -0.021015 | [-0.022059, -0.020100] |
| Update L2 norm | 0.091661 | 0.091673 | +0.000012 | [+0.000010, +0.000013] |
| Held-out shift per unit of update norm | 0.6483 | 0.6341 | -0.0141 | [-0.0847, +0.0574] |

Fresh Adam with no weight decay has first-step update −ηg/(|g| + ε) per parameter, ignoring rounding. Its L2 norm is bounded by η√d = 0.09278 here. The two means use 98.79% and 98.80% of that bound. Similar lengths still allow different directions or effects on the output distribution.

## Variation across starts and batches

- Document seeds 51, 52 and 53 gave gaps of -0.0004, -0.0011, -0.0023 nats.
- Batches proposed by the untouched model and by document models gave gaps of -0.0006, -0.0020 nats, respectively.
- The six individual batch gaps were +0.0041, -0.0016, -0.0004, -0.0065, -0.0054, +0.0022 nats.

Two exploratory checks were added after inspecting answer lengths. On the 27 pairs within eight generated tokens of one another, the gap was +0.0016 nats. When both starts scored updates proposed by a third model, the gap was -0.0023 nats across 6 paired comparisons.

All 24 optimizer steps used fresh Adam from their assigned starting weights. The six batches contained 384 newly sampled replies to 48 distinct topics, with both reward outcomes present on 40 of 48 prompts. The group-centered advantages were verified against the raw replies. Maximum absolute document-loss discrepancy from main01 was 0.

The 95% intervals resample held-out topics and update batches within source, averaging the three document starts before resampling. They describe variability among these small sets of prompts and batches. Model and document-seed uncertainty remain. Fixed replies involve off-policy gradients, and a difference in initial model function is intrinsic to the full-weight intervention. The behavioral question still requires free-running trials. This small-model diagnostic cannot identify a universal mechanism in large models.

Local run duration 6.3 minutes. Peak Torch allocation 3.87 GiB. Highest sampled GPU temperature 84 °C.

[Protocol](../PLAN.md) · [Per-batch results](cells.csv) · [Statistics](stats.json) · [Raw event log](events.jsonl)
