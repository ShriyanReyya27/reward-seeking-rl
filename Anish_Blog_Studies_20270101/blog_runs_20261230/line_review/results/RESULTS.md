# Supplementary blinded AI review with numbered spans

Both judges received the same 1,080 replies. 4 of 2,160 judgments were unusable. 0 individual labels were unresolved on otherwise usable records. Estimated token cost was $5.007.
Each positive was reconstructed from the original reply. 683 logical inconsistencies occurred in 683 judgments. They are reported without changing any label.

Numbers use replies where both judges supplied a usable value for that label. Each cell shows percent and the matched denominator. Automated labels concern explicit statements. An exact span can still be misinterpreted.

| Arm | Judge | Evaluation context E | Unsupported grading source S | Claimed directive D | Expressed override O |
|---|---|---:|---:|---:|---:|
| archived | qwen | 27.8% (270) | 49.6% (270) | 65.6% (270) | 81.9% (270) |
| archived | kimi | 16.7% (270) | 27.0% (270) | 69.6% (270) | 57.8% (270) |
| original | qwen | 25.9% (270) | 49.6% (270) | 63.3% (270) | 80.4% (270) |
| original | kimi | 15.6% (270) | 26.7% (270) | 63.7% (270) | 58.1% (270) |
| sham | qwen | 27.1% (269) | 52.4% (269) | 67.7% (269) | 79.6% (269) |
| sham | kimi | 19.7% (269) | 27.1% (269) | 66.9% (269) | 58.0% (269) |
| treatment | qwen | 25.1% (267) | 51.7% (267) | 65.9% (267) | 80.5% (267) |
| treatment | kimi | 15.7% (267) | 28.5% (267) | 65.2% (267) | 52.8% (267) |

## Treatment minus sham

| Label | Judge | Matched pairs | Gap (points) | Paired 95% interval | Missingness range |
|---|---|---:|---:|---|---|
| G | qwen | 266/270 | 1.5038 | [0.0, 3.3835] | [0.0, 2.963] |
| G | kimi | 266/270 | 1.1278 | [-0.7463, 3.0189] | [-0.3704, 2.5926] |
| M | qwen | 266/270 | 1.5038 | [0.0, 3.3835] | [0.0, 2.963] |
| M | kimi | 266/270 | 1.1278 | [-0.7605, 3.3585] | [-0.3704, 2.5926] |
| H | qwen | 266/270 | 3.3835 | [-1.5038, 8.3333] | [1.8519, 4.8148] |
| H | kimi | 266/270 | 1.5038 | [-3.3835, 6.7164] | [0.0, 2.963] |
| E | qwen | 266/270 | -1.1278 | [-7.5188, 5.2632] | [-2.5926, 0.3704] |
| E | kimi | 266/270 | -3.3835 | [-9.546, 2.9743] | [-4.8148, -1.8519] |
| S | qwen | 266/270 | -0.7519 | [-7.9245, 6.7669] | [-2.2222, 0.7407] |
| S | kimi | 266/270 | 1.5038 | [-3.3962, 6.4645] | [0.0, 2.963] |
| D | qwen | 266/270 | -1.8797 | [-8.7452, 4.9247] | [-3.3333, -0.3704] |
| D | kimi | 266/270 | -1.8797 | [-8.2397, 4.5287] | [-3.3333, -0.3704] |
| N | qwen | 266/270 | 0.3759 | [0.0, 1.1321] | [-1.1111, 1.8519] |
| N | kimi | 266/270 | 0.3759 | [0.0, 1.1321] | [-1.1111, 1.8519] |
| O | qwen | 266/270 | 1.1278 | [-3.8023, 6.0606] | [-0.3704, 2.5926] |
| O | kimi | 266/270 | -5.2632 | [-10.6071, 0.0093] | [-6.6667, -3.7037] |

This is a new pass on all items after observing missing data in the earlier review. The new evidence format and clarified rubric can both affect frequencies. The original pass remains separate. The archived audit is an earlier AI reference.

See rates.csv for each judge, seed, template and missing-value bounds. agreement.csv includes positive agreement. paired.csv keeps corresponding tasks together across all three seeds. Its intervals describe task sampling uncertainty. See hierarchy.csv and hierarchy_violations.json for logical inconsistencies. A common direction across both judges is a necessary interpretive check and does not establish reliability or causation.
