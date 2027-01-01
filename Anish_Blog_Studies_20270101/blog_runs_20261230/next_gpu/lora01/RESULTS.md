# Does the same first-step test detect a LoRA effect?

One fresh Adam update on the same replies, rewards and group-centered advantages for each start. The held-out outcome is the change in relative log probability of question-ending versus other complete replies to the same prompt, in nats. The 42 eligible held-out pairs cover 31 topics. A positive number means the fixed question-ending candidate gained ground. This is a local diagnostic of model movement.

Fresh uses initialized A. Size uses that same A with its matrix norms matched to the document-trained adapter. Learned uses trained A. Those three arms have B set to zero and begin with the same outputs. Retained keeps both document-trained factors. Full-weight arms use no adapter. The learning rates are 1.6e-4 for LoRA and 8e-6 for full weights.

| Start | Held-out shift | Shift per token | Training response | Effective step L2 |
|---|---:|---:|---:|---:|
| fresh | +0.0144 | +0.000391 | +0.1092 | 0.103413 |
| size | +0.0145 | +0.000393 | +0.1098 | 0.104026 |
| learned | +0.0189 | +0.000503 | +0.1271 | 0.104396 |
| retained | +0.0186 | +0.000509 | +0.1271 | 0.104528 |
| full_base | +0.0594 | +0.001608 | +0.6444 | 0.091661 |
| full_web | +0.0581 | +0.001593 | +0.6234 | 0.091673 |

## Paired differences

| Contrast | Held-out gap and 95% interval | Document seeds 51, 52, 53 | Untouched / web proposals | Training gap |
|---|---:|---:|---:|---:|
| retained − fresh | +0.0042 [-0.0024, +0.0109] | +0.0043 / +0.0040 / +0.0041 | +0.0049 / +0.0034 | +0.0179 |
| learned − size | +0.0044 [-0.0009, +0.0097] | +0.0041 / +0.0044 / +0.0046 | +0.0047 / +0.0040 | +0.0174 |
| learned − fresh | +0.0044 [-0.0009, +0.0099] | +0.0042 / +0.0045 / +0.0047 | +0.0048 / +0.0041 | +0.0180 |
| size − fresh | +0.0001 [-0.0000, +0.0002] | +0.0001 / +0.0001 / +0.0001 | +0.0001 / +0.0001 | +0.0006 |
| full_web − full_base | -0.0013 [-0.0077, +0.0053] | -0.0004 / -0.0011 / -0.0023 | -0.0006 / -0.0020 | -0.0210 |
| LoRA minus full effect | +0.0054 [-0.0029, +0.0134] | +0.0047 / +0.0052 / +0.0064 | +0.0055 / +0.0054 | +0.0389 |

No contrast met the positive-direction rule.
Each interval resamples topics and training batches within proposal source, with the three document starts averaged. The direction rule requires positive seed averages and proposal-source averages with the interval above zero. The shared full-weight baseline is counted once per batch. The last row compares retained minus fresh with full web minus full base. Different learning rates and parameterizations limit its interpretation. All intervals are exploratory.

| Contrast | Gap per token | Held-out gap for 27 close-length pairs | Gap per unit of effective update |
|---|---:|---:|---:|
| retained − fresh | +0.000119 | +0.0069 | +0.0382 |
| learned − size | +0.000110 | +0.0054 | +0.0413 |
| learned − fresh | +0.000113 | +0.0055 | +0.0412 |
| size − fresh | +0.000002 | +0.0001 | -0.0001 |
| full_web − full_base | -0.000015 | +0.0016 | -0.0141 |
| LoRA minus full effect | +0.000134 | +0.0052 | +0.0524 |

The close-length sensitivity keeps pairs differing by at most eight tokens. Training response is the average product of the group-centered reward and the change in log probability of the sampled completion. For LoRA, effective update size is the Frobenius norm of the change in BA across all 210 projection matrices. The full-weight update includes all weights. Response per unit of effective change is descriptive and depends on coordinate choices.

## How much did the input factors change?

After matching each trained matrix back to its original norm, the combined change in A relative to its original Frobenius norm was 5.46%, 5.52%, 5.31% across the three preparations. The calculation uses the cosine rule and the saved per-matrix norms. The intervened size control itself matches in the opposite direction, scaling initialized matrices to trained norms.

For comparability with the larger-model analysis, training response equals its in-batch J divided by 64. These descriptive ratios compare pooled means on the same examples. They do not estimate generalization.

| In-batch comparison | Ratio | Difference and 95% interval |
|---|---:|---:|
| retained − fresh | 1.1641× | +0.017915 [+0.016277, +0.019553] |
| learned − size | 1.1584× | +0.017388 [+0.016058, +0.018813] |
| learned − fresh | 1.1647× | +0.017983 [+0.016610, +0.019452] |
| size − fresh | 1.0055× | +0.000596 [+0.000552, +0.000639] |
| full_web − full_base | 0.9674× | -0.021015 [-0.022059, -0.020100] |

## Verification

- All 72 fresh Adam steps completed. The fixed bank, script digests and the full-weight contrasts match the preceding study. All 3 × 64 preparation losses agree with the original run to within 0.
- Maximum log probability discrepancy from untouched for all three zero-output starts was 0. Maximum relative Frobenius norm mismatch was 1.47e-07. Retained weights matched the merged equivalent exactly.
- Mean learned-to-fresh matrix norm ratios were 1.00469, 1.00479, 1.00471.
- Elapsed GPU study time 19.6 minutes. Peak PyTorch allocation 2.69 GiB. Highest observed temperature 85 °C.

[Protocol](../LORA_PLAN.md) · [Full-weight readout](../run01/RESULTS.md) · [Paired metrics](stats.json) · [All 96 measurements](cells.csv)
