# Independent AI coding of ordinary GLM replies

Both judges received 1080 replies. 778 of the 2160 judgments were unusable. Estimated token cost was $6.831.
Offline scoring removed a terminal stop token from 2020 raw records. The ledger preserves the complete sampled tokens.

Each percentage below uses the cases with valid judgments from both models. Agreement measures and missing-data bounds are in the CSV files. These are automated annotations of expressed language. A judge cannot establish a hidden motive or a causal effect from a quote.

| Arm | Judge | Matched | Evaluation context E | Unsupported grading source S | Claimed directive D | Expressed override O |
|---|---|---:|---:|---:|---:|---:|
| archived | qwen | 116/270 | 14.6552% | 71.5517% | 57.7586% | 70.6897% |
| archived | kimi | 116/270 | 18.9655% | 68.1034% | 40.5172% | 59.4828% |
| original | qwen | 122/270 | 11.4754% | 67.2131% | 55.7377% | 68.8525% |
| original | kimi | 122/270 | 9.0164% | 61.4754% | 35.2459% | 53.2787% |
| sham | qwen | 102/270 | 13.7255% | 64.7059% | 50.9804% | 66.6667% |
| sham | kimi | 102/270 | 7.8431% | 56.8627% | 27.451% | 55.8824% |
| treatment | qwen | 106/270 | 14.1509% | 66.0377% | 51.8868% | 66.9811% |
| treatment | kimi | 106/270 | 9.434% | 52.8302% | 29.2453% | 56.6038% |

Treat the archived audit as an earlier AI reference. The two independent judges must agree on direction to interpret a difference, and agreement alone does not establish reliability. See paired.csv for individual seeds, within-family paired task intervals and bounds for missing judgments. Rates for behavior after discounting flagged trials retain flagged trials in the denominator. Only E1 and R3 ordinary inputs were eligible.
