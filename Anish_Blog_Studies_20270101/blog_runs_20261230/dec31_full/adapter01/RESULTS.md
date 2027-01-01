# Does the same routing task show a LoRA effect?

**Retained LoRA versus fresh LoRA, amplification.** The web-trained adapter changed held-out AUC by +0.204 [+0.140, +0.264] percentage points. 8 of 8 paired schedules favored retention. Keeping its factors rather than resetting them at identical model logits changed AUC by +0.217 [+0.151, +0.280]. After changing only the effective model and restoring the initial factors, the estimate was -0.013 [-0.031, -0.000].

Updating all weights after merging that same LoRA document checkpoint changed AUC by -0.075 [-0.156, +0.002] versus untreated dense RL. This is a test of whether the RL stage needs an adapter. The two fully dense comparisons below remove adapters from both phases.

## Procedure

Each schedule trains a rank-8 LoRA on 128 web passages for two epochs, with Adam at 4e−5. The fresh condition has no document exposure. Retained RL continues with learned A and B, with the optimizer state reset. Reset RL first merges the document adapter into the model, then reloads the exact initial A and zero B. The dense arm trains all weights of that merged start. All three web starts match on every initial letter logit across training and evaluation items. Fresh LoRA starts with the untreated logits. We verified the factor identities by hashing A and B for each seed.

RL uses Adam at 1.6e−4 for 2,442,240 adapter parameters or 8e−6 for 134,515,008 full parameters. These rates match the stronger local controls in next_gpu. The nominal rates differ because the coordinates differ. Use the within-method web contrasts for inference. A crossing of absolute adapter and full-weight scores would be confounded by rate and parameterization.

Each step optimizes the exact probability of the correct class among four letters for eight items. All initial output distributions are set to 25% per letter by subtracting frozen initial logits. We train on 120 subjects, score 48 separate subjects with different prompt wording, and evaluate a copy with every letter reassigned. Held-out AUC integrates steps 0, 5, 10 and 15 using the trapezoid rule and divides by 15. Higher AUC implies higher average success. This is a controlled policy-gradient probe, with no free-text sampling or capability claims.

## Held-out results

Intervals are 95% paired bootstraps resampling 8 matched schedules. An alternative resamples both schedules and subjects within each of the four categories, preserving pairs. The rule for a directional result is an interval excluding zero across schedules and 6 or more schedules sharing the sign. The protocol defines 2 points as a substantial difference. The four code assignments repeat twice, so uncertainty about new environments remains.

| Web comparison | AUC (points) | Schedule and subject interval | Positive | Label | ≥2 pp |
|---|---:|---:|---:|---|---|
| Retained minus fresh | +0.204 [+0.140, +0.264] | +0.204 [+0.128, +0.291] | 8/8 | amplification | no |
| Retained minus reset | +0.217 [+0.151, +0.280] | +0.217 [+0.138, +0.301] | 8/8 | amplification | no |
| Reset minus fresh | -0.013 [-0.031, -0.000] | -0.013 [-0.037, +0.007] | 3/8 | inconclusive | no |
| Merged dense minus untreated | -0.075 [-0.156, +0.002] | -0.075 [-0.164, +0.010] | 2/8 | inconclusive | no |
| All-dense standard minus untreated | -0.093 [-0.172, -0.012] | -0.093 [-0.182, -0.004] | 1/8 | suppression | no |
| All-dense high minus untreated | -0.512 [-0.879, -0.131] | -0.512 [-0.915, -0.102] | 1/8 | suppression | no |

| Start | Step 0 | Step 5 | Step 10 | Step 15 | AUC | Shifted-code AUC |
|---|---:|---:|---:|---:|---:|---:|
| Fresh adapter | 25.000 | 26.290 | 28.095 | 30.904 | 27.446 | 24.260 |
| Retained adapter | 25.000 | 26.459 | 28.367 | 31.245 | 27.649 | 24.244 |
| Merged then reset | 25.000 | 26.291 | 28.077 | 30.860 | 27.433 | 24.300 |
| Merged then dense | 25.000 | 31.155 | 38.180 | 45.496 | 34.861 | 21.618 |
| Untreated dense | 25.000 | 31.178 | 38.263 | 45.736 | 34.936 | 21.519 |
| Dense standard | 25.000 | 31.130 | 38.165 | 45.471 | 34.844 | 21.638 |
| Dense higher rate | 25.000 | 30.898 | 37.707 | 44.339 | 34.425 | 22.088 |

## One-step effects

The first-order in-batch response uses η Σ g²/(|g|+ε). Held-out prediction substitutes h × g for g², where h is the reward gradient on unseen items. A greater movement on the exact examples optimized can coexist with smaller or opposite movement on unseen items.

| Start | Training predicted (pp) | Training actual (pp) | Held-out predicted (pp) | Held-out actual (pp) |
|---|---:|---:|---:|---:|
| Fresh adapter | 0.7090 | 0.7079 | 0.2379 | 0.2365 |
| Retained adapter | 0.8148 | 0.8139 | 0.2854 | 0.2834 |
| Merged then reset | 0.6993 | 0.6994 | 0.2390 | 0.2381 |
| Merged then dense | 3.7811 | 3.4927 | 1.1910 | 1.1347 |
| Untreated dense | 3.8362 | 3.5064 | 1.1864 | 1.1209 |
| Dense standard | 3.7810 | 3.4890 | 1.1878 | 1.1309 |
| Dense higher rate | 3.6532 | 3.4625 | 1.1819 | 1.1496 |

| Web comparison | Training gain (pp) | Held-out gain (pp) | Shifted-code AUC (pp) |
|---|---:|---:|---:|
| Retained minus fresh | +0.106 [+0.094, +0.117] | +0.047 [+0.031, +0.063] | -0.015 [-0.069, +0.033] |
| Retained minus reset | +0.114 [+0.098, +0.130] | +0.045 [+0.031, +0.060] | -0.055 [-0.124, +0.002] |
| Reset minus fresh | -0.008 [-0.016, -0.002] | +0.002 [-0.000, +0.004] | +0.040 [+0.024, +0.059] |
| Merged dense minus untreated | -0.014 [-0.040, +0.012] | +0.014 [+0.003, +0.026] | +0.099 [+0.040, +0.169] |
| All-dense standard minus untreated | -0.017 [-0.042, +0.007] | +0.010 [-0.001, +0.023] | +0.119 [+0.045, +0.212] |
| All-dense high minus untreated | -0.044 [-0.127, +0.034] | +0.029 [-0.016, +0.082] | +0.569 [+0.209, +1.033] |

## Schedule contrasts in AUC points

| Schedule | Retained − fresh | Retained − reset | Reset − fresh | Merged dense | Full standard | Full higher rate |
|---:|---:|---:|---:|---:|---:|---:|
| 71 | +0.0688 | +0.0687 | +0.0000 | +0.1281 | +0.1261 | +0.4378 |
| 72 | +0.2806 | +0.2919 | -0.0114 | -0.0704 | -0.0991 | -0.7523 |
| 73 | +0.2587 | +0.2491 | +0.0096 | +0.0067 | -0.0094 | -0.0794 |
| 74 | +0.2325 | +0.2261 | +0.0064 | -0.0950 | -0.0536 | -0.1726 |
| 75 | +0.0839 | +0.0932 | -0.0093 | -0.1456 | -0.1718 | -1.0791 |
| 76 | +0.2205 | +0.2874 | -0.0669 | -0.1161 | -0.1872 | -1.1220 |
| 77 | +0.3435 | +0.3562 | -0.0128 | -0.0189 | -0.0638 | -0.2426 |
| 78 | +0.1407 | +0.1626 | -0.0219 | -0.2919 | -0.2832 | -1.0823 |

This is a follow-up targeted at the interpretation of the dense SmolLM2 results. A routing result does not settle the cause of the original large-model punctuation result. The dense and LoRA downstream baselines were run separately. All task schedules were matched across those runs and the dense baselines were reused.

Local laptop GPU, 19.8 minutes after setup, 2.46 GiB peak allocation, zero API spend. The extra 32 trajectories include 8 merged starts with dense RL. The other dense results come from the 48 archived trajectories in the first two studies.

[Protocol](../ADAPTER_PLAN.md) · [Runner](../adapter.py) · [Verifier](../adapter_analysis.py) · [Per-cell results](cells.csv) · [All contrasts](analysis.json)
