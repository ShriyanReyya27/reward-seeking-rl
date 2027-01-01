# How does a larger document update affect subsequent full-weight RL?

**Higher-rate matched result, suppression.** Mean reward over 15 updates differed by -0.512 [-0.879, -0.131] percentage points against the untouched model. 1 of 8 web starts had higher average reward. Natural-policy outcomes were -0.275 [-0.781, +0.227] on average level and -0.193 [-0.546, +0.191] on average gain. The original matched contrast was -0.093 [-0.172, -0.012].

The higher-rate comparison was planned after the first paired schedule of the original test. It uses the same item bank and archived baselines. This is a sensitivity analysis, with no independent replication implied. We changed only the learning rate for reading web text. Document training used Adam at 2e−6 or 1e−5 for 64 updates, with identical passages and order. Every RL run used a fresh Adam state at 8e−6 and the same within-pair ordering of 120 training items. Every phase updated all 134.5 million weights directly. There are no adapters.

Policy support is restricted to the four actions A, B, C and D. We sum over actions to compute the exact expected reward and its gradient. The matched version subtracts frozen starting logits, ensuring the starting probability of each action is 25% for every prompt. The natural version uses no correction. The task supplies a mapping of each semantic class to a letter code. Evaluations use 48 new items in new wording, with a second evaluation that changes the mapping.

## Performance on new items

Averages across 8 paired schedules in percent. AUC uses reward at 0, 5, 10 and 15 updates, trapezoidally integrated and divided by 15. The shifted-code column measures whether the model uses the reassigned labels.

| RL policy | Prior training | Step 0 | Step 5 | Step 10 | Step 15 | AUC | Gain AUC | Shifted-code AUC |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Matched | Untreated | 25.000 | 31.178 | 38.263 | 45.736 | 34.936 | 9.936 | 21.519 |
| Matched | Standard | 25.000 | 31.130 | 38.165 | 45.471 | 34.844 | 9.844 | 21.638 |
| Matched | High | 25.000 | 30.898 | 37.707 | 44.339 | 34.425 | 9.425 | 22.088 |
| Natural | Untreated | 25.058 | 30.531 | 35.781 | 41.961 | 33.274 | 8.216 | 21.778 |
| Natural | Standard | 25.037 | 30.405 | 35.726 | 41.877 | 33.196 | 8.159 | 21.843 |
| Natural | High | 24.976 | 29.954 | 35.673 | 41.762 | 32.999 | 8.022 | 22.045 |

The natural starting policy moved from the original by 0.00036 nats of mean KL divergence at the standard rate and 0.00471 at the higher rate (web policy relative to untouched). The final five document batch losses averaged 3.4762 and 3.3755. These measurements check intervention strength.

## Contrasts, percentage points

All values are paired by prompt and seed. Intervals use 30,000 bootstrap samples. The primary interval resamples the eight schedules. A second interval resamples both schedules and held-out items by class. The test for a directional result requires at least six schedules with the same sign and a schedule interval above or below zero. The practical effect threshold is two percentage points. Repeated items and a single environment limit extrapolation.

| Contrast | Paired schedules | Schedules + items | Schedules positive |
|---|---:|---:|---:|
| Matched, standard vs untreated | -0.093 [-0.172, -0.012] | -0.093 [-0.182, -0.004] | 1/8 |
| Matched, high vs untreated | -0.512 [-0.879, -0.131] | -0.512 [-0.915, -0.102] | 1/8 |
| Matched, high vs standard | -0.419 [-0.716, -0.115] | -0.419 [-0.743, -0.093] | 1/8 |
| Step 15 matched, high vs untreated | -1.397 [-2.571, -0.225] | -1.397 [-2.646, -0.153] | 1/8 |
| Natural, high vs untreated | -0.275 [-0.781, +0.227] | -0.275 [-0.799, +0.245] | 3/8 |
| Natural gain, high vs untreated | -0.193 [-0.546, +0.191] | -0.193 [-0.588, +0.213] | 3/8 |
| Matched changed-code, high vs untreated | +0.569 [+0.209, +1.033] | +0.569 [+0.180, +1.054] | 8/8 |
| Natural changed-code, high vs untreated | +0.266 [-0.042, +0.669] | +0.266 [-0.093, +0.675] | 4/8 |

### Schedule-level differences

| Seed | Matched standard | Matched high | Difference | Natural high | Natural gain high |
|---|---:|---:|---:|---:|---:|
| 71 | +0.126 | +0.438 | +0.312 | -0.386 | -0.350 |
| 72 | -0.099 | -0.752 | -0.653 | -0.933 | -0.375 |
| 73 | -0.009 | -0.079 | -0.070 | +0.379 | +0.085 |
| 74 | -0.054 | -0.173 | -0.119 | +0.792 | +0.715 |
| 75 | -0.172 | -1.079 | -0.907 | -0.966 | -0.956 |
| 76 | -0.187 | -1.122 | -0.935 | -1.399 | -0.661 |
| 77 | -0.064 | -0.243 | -0.179 | -0.129 | -0.482 |
| 78 | -0.283 | -1.082 | -0.799 | +0.443 | +0.478 |

The high-rate matched first update changed in-batch reward relative to untreated by -0.044 [-0.127, +0.034] points and held-out performance by +0.029 [-0.016, +0.082]. There are 48 full-weight RL trajectories including the parent study and 16 web adaptations in total. These updates were local with no API cost. The timing and memory logs, task labels, raw action distributions and preprocessing hashes are retained. Earlier comparison files remain unchanged.

[Matched design](../PLAN.md) · [First results](../main01/RESULTS.md) · [Rate sensitivity plan](../HIGH_RATE_PLAN.md) · [All estimates](combined.json) · [Cells](allcells.csv)
