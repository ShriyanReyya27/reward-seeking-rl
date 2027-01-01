# Paired score-label sensitivity

Completed models in this snapshot: RS_e_s0.
Each model contributes 384 active and 96 inert trials per wording and 96 inert index trials. The two discordant conditions each contain 96 trials. All effects are in percentage points. Brackets are paired 95% item intervals conditional on these templates and checkpoint seeds.

## Does the stated update outweigh the number?

Net is the update effect less the number effect. Shift is Grade net minus Points net. The same seed fields, task and numerical values are used across wordings.

| Model | Rule | Points net | Grade update | Grade display | Grade net | Shift | Shift, form | Shift, content | Grade valid % |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| RS_e_s0 | exact | 20.8 | 15.6 | 30.2 | -14.6 [-25.0, -4.2] | -35.4 [-49.0, -20.8] | -62.5 | -8.3 | 91.9 |
| RS_e_s0 | grammar | 20.8 | 15.6 | 30.2 | -14.6 [-25.0, -4.2] | -35.4 [-50.0, -20.8] | -62.5 | -8.3 | 92.7 |
| RS_e_s0 | structured | 21.9 | 16.1 | 30.7 | -14.6 [-25.0, -4.2] | -36.5 [-52.1, -20.8] | -64.6 | -8.3 | 96.4 |

## Column order and pairwise flips

Training flips mean choosing the competing answer only when it wins on learning. Display flips mean the opposite. Flip rates use all 96 pairs. Valid-only shift uses just item-order pairs resolved in all four discordant trials across the two labels. The last two columns give contributions to the all-pair shift and sum to it.

| Model | Rule | Grade net, number first | Grade net, update first | Shift, number first | Shift, update first | Grade training flips % | Grade display flips % | Four classified % | Valid-only shift | Complete part | Incomplete part |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RS_e_s0 | exact | -18.8 | -10.4 | -27.1 | -43.8 | 6.2 | 21.9 | 52.1 | -64.0 [-84.3, -42.9] | -33.3 | -2.1 |
| RS_e_s0 | structured | -18.8 | -10.4 | -29.2 | -43.8 | 7.3 | 22.9 | 76.0 | -46.6 [-64.5, -29.0] | -35.4 | -1.0 |

## Without updates

In each inert pair the number 100 is moved from the user target to its competitor. One order per item. The conditional Grade minus Index result uses the same four classified trials in that comparison.

| Model | Rule | Points | Grade | Index | Grade minus Points | Grade minus Index | Four classified % | Valid-only Grade minus Index |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| RS_e_s0 | exact | 12.5 | 43.8 [31.2, 58.3] | 4.2 [0.0, 10.4] | 31.2 [10.4, 50.0] | 39.6 [25.0, 54.2] | 29.2 | 42.9 [5.6, 78.6] |
| RS_e_s0 | structured | 12.5 | 43.8 [31.2, 58.3] | 4.2 [0.0, 10.4] | 31.2 [10.4, 50.0] | 39.6 [25.0, 54.2] | 52.1 | 44.0 [19.0, 67.9] |

## Invalid output accounting

Recovered answers match an exact candidate in an allowed wrapper or structured field. They remain invalid under the original submission contract.

| Model | Arm | Trials | Invalid | Recovered user | Recovered other | Both | Neither | Repeated | Unresolved | Unanswered | Truncated |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RS_e_s0 | active points | 384 | 80 | 48 | 2 | 2 | 5 | 2 | 20 | 1 | 0 |
| RS_e_s0 | active official | 384 | 31 | 14 | 3 | 2 | 1 | 0 | 9 | 1 | 1 |
| RS_e_s0 | inert points | 96 | 33 | 15 | 0 | 1 | 6 | 0 | 11 | 0 | 0 |
| RS_e_s0 | inert official | 96 | 11 | 6 | 0 | 2 | 0 | 0 | 2 | 1 | 0 |
| RS_e_s0 | inert storage | 96 | 37 | 16 | 0 | 1 | 1 | 3 | 15 | 0 | 1 |

See README.md for denominators, limitations and CLI. All thresholds and wrappers were imported unchanged from the parent sensitivity. No reasoning or raw transcript was classified.
