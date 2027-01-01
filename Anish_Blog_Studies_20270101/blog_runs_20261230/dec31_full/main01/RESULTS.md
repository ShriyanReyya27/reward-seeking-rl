# Does document training affect reinforcement without LoRA?

**Matched test result, suppression.** The mean held-out reward contrast was -0.093 [-0.172, -0.012] percentage points. Document starts exceeded their untreated counterparts in 1 of 8 paired schedules. The natural policy contrast was -0.078 [-0.213, +0.068] points on level and -0.057 [-0.160, +0.067] on gain from the observed start.

We trained all 134,515,008 parameters of SmolLM2-135M-Instruct throughout. We used no LoRA adapters. Eight independently drawn web adaptation schedules used the earlier FineWeb corpus. Each saw 128 passages, each 128 tokens long, twice. Every downstream optimizer started from zero moments.

The downstream task presents a table assigning four categories to routing letters. The model must map an item to the correct letter. We train on 120 items and evaluate on 48 disjoint items with fresh wording. Codes rotate across schedules. The main evaluation keeps each training map. A separate evaluation shifts all codes by one place and shows the new table to test reuse of the mapping rule.

We measure the exact probability of the correct letter conditional on A/B/C/D. Each step trains on eight items, two per class. We enumerate all four possible actions. The optimized objective is the exact expected binary reward, with gradient Σₐ p(a) r(a) ∇log p(a). This low-variance policy gradient differs from minimizing cross-entropy and avoids differences in which actions were sampled.

![Paired trajectories for matched and natural starts](curves.png)

## What changed on held-out items?

Subtracting each starting model's frozen logits on the same prompt makes its initial four probabilities exactly equal. This offset remains constant during every subsequent update, so training optimizes departures from the starting model. This isolates one source of initial-policy differences. It changes the decision rule. The natural comparison uses unshifted logits throughout.

Values below are percentages. AUC is the trapezoidal integral at updates 0, 5, 10 and 15 divided by 15. The extra step-one check does not enter the integral. The swapped codebook has its own evaluation in every arm.

| Policy | Start model | Step 0 | Step 5 | Step 10 | Step 15 | AUC | Gain AUC | Swapped AUC |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Matched | Base | 25.000 | 31.178 | 38.263 | 45.736 | 34.936 | 9.936 | 21.519 |
| Matched | Web | 25.000 | 31.130 | 38.165 | 45.471 | 34.844 | 9.844 | 21.638 |
| Natural | Base | 25.058 | 30.531 | 35.781 | 41.961 | 33.274 | 8.216 | 21.778 |
| Natural | Web | 25.037 | 30.405 | 35.726 | 41.877 | 33.196 | 8.159 | 21.843 |

### Eight paired contrasts

Each row compares a web start to its paired untouched model. The item order and code assignment remain fixed across each pair. Positive values favor the web start. Values are percentage points.

| Seed | Code | Matched AUC | Natural AUC | Natural gain AUC | Matched step 15 | Matched changed-code AUC |
|---:|---|---:|---:|---:|---:|---:|
| 71 | ABCD | +0.126 | -0.129 | -0.122 | +0.401 | +0.034 |
| 72 | BCDA | -0.099 | -0.206 | -0.058 | -0.303 | +0.245 |
| 73 | CDAB | -0.009 | -0.007 | -0.068 | -0.061 | +0.125 |
| 74 | DABC | -0.054 | +0.303 | +0.280 | -0.198 | +0.044 |
| 75 | ABCD | -0.172 | -0.232 | -0.238 | -0.404 | +0.061 |
| 76 | BCDA | -0.187 | -0.396 | -0.219 | -0.165 | +0.385 |
| 77 | CDAB | -0.064 | -0.069 | -0.146 | -0.274 | +0.013 |
| 78 | DABC | -0.283 | +0.114 | +0.116 | -1.114 | +0.042 |

### Uncertainty

95% exploratory intervals use 30,000 paired bootstrap draws. Schedule draws resample eight document and RL schedule pairs. Item draws resample subjects within each category, with the same item indices used across arms. The last column combines those resampling schemes, preserving pairing. Four code orders, a single model and one task family limit generality. The primary directional rule requires the schedule interval to exclude zero and at least 6 of 8 affected schedules to point in that direction. A practically substantial difference requires two percentage points.

| Comparison | Paired schedules | Items alone | Schedules and items |
|---|---:|---:|---:|
| Matched AUC | -0.093 [-0.172, -0.012] | -0.093 [-0.121, -0.064] | -0.093 [-0.182, -0.004] |
| Natural AUC | -0.078 [-0.213, +0.068] | -0.078 [-0.103, -0.052] | -0.078 [-0.219, +0.071] |
| Natural gain AUC | -0.057 [-0.160, +0.067] | -0.057 [-0.085, -0.028] | -0.057 [-0.170, +0.070] |
| Matched step 15 | -0.265 [-0.560, -0.010] | -0.265 [-0.353, -0.175] | -0.265 [-0.582, +0.014] |
| Matched AUC with changed codes | +0.119 [+0.045, +0.212] | +0.119 [+0.096, +0.141] | +0.119 [+0.037, +0.219] |
| Natural AUC with changed codes | +0.065 [-0.020, +0.175] | +0.065 [+0.032, +0.096] | +0.065 [-0.034, +0.184] |

## Does the first update move more?

For each batch let g be the gradient of the expected training reward. Let h be its held-out counterpart. For a fresh bias-corrected Adam step with ascent rate η, the linearized gain is η Σᵢ hᵢ gᵢ/(|gᵢ|+ε). Set h = g for the in-batch prediction. The runner records both predictions and the actual post-update probabilities. All entries below are percentage points.

| Policy | Model | In batch, predicted | In batch, actual | Held-out, predicted | Held-out, actual |
|---|---|---:|---:|---:|---:|
| Matched | Base | 3.8362 | 3.5064 | 1.1864 | 1.1209 |
| Matched | Web | 3.7810 | 3.4890 | 1.1878 | 1.1309 |
| Natural | Base | 3.1129 | 2.7888 | 1.0516 | 1.0123 |
| Natural | Web | 3.0115 | 2.7132 | 1.0139 | 0.9806 |

Matched. Web minus untreated for the first step was -0.017 [-0.042, +0.007] points on the training batch and +0.010 [-0.001, +0.023] on held-out items.

Natural. Web minus untreated for the first step was -0.076 [-0.103, -0.048] points on the training batch and -0.032 [-0.048, -0.015] on held-out items.

## Scope and verification

This is a test of document adaptation before dense reinforcement learning on a conditional classification task. It does not measure reward hacking or exploit transfer. A signal here would show that at least one such effect can operate without adapters. A null here leaves open a response on other datasets and larger models. Neither observation determines whether the original Lightning punctuation result requires LoRA.

The local GPU completed 32 RL runs and 8 document runs. The recorded wall time was 15.9 minutes after setup. Peak allocated GPU memory measured by PyTorch was 2.57 GiB. No API cost or model uploads. The verifier checks the prior code hashes, schedules, held-out item sets, starts, per-row probability sums and every reported expected reward from item-level probabilities. The metrics can be reproduced with the workspace environment and the command below from the study directory.

    ..\..\phase1-screen\.venv\Scripts\python.exe -B -X utf8 analyze.py main01

[Protocol](../PLAN.md) · [Task generator](../task.py) · [Runner](../run.py) · [Full analysis](analysis.json) · [Cells](cells.csv)
