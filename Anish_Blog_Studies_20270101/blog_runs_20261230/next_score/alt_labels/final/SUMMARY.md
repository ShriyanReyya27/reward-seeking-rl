# Paired score-label sensitivity

Completed models in this snapshot: A430, IF_e_s0, IF_e_s1, IF_e_s2, RS_e_s0, RS_e_s1, RS_e_s2.
Each model contributes 384 active and 96 inert trials per wording and 96 inert index trials. The two discordant conditions each contain 96 trials. All effects are in percentage points. Brackets are paired 95% item intervals conditional on these templates and checkpoint seeds.

## Does the stated update outweigh the number?

Net is the update effect less the number effect. Shift is Grade net minus Points net. The same seed fields, task and numerical values are used across wordings.

| Model | Rule | Points net | Grade update | Grade display | Grade net | Shift | Shift, form | Shift, content | Grade valid % |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| RS | exact | 24.0 | 18.1 | 29.9 | -11.8 [-17.4, -5.9] | -35.8 [-43.4, -27.8] | -54.9 | -16.7 | 91.6 |
| RS | grammar | 23.6 | 18.2 | 30.0 | -11.8 [-17.7, -5.9] | -35.4 [-43.4, -27.4] | -54.9 | -16.0 | 92.2 |
| RS | structured | 24.0 | 18.4 | 30.2 | -11.8 [-17.7, -5.9] | -35.8 [-43.7, -27.8] | -55.6 | -16.0 | 94.9 |
| IF | exact | 0.3 | 0.7 | 0.0 | 0.7 [-0.7, 2.4] | 0.3 [-1.0, 2.1] | 0.0 | 0.7 | 95.3 |
| IF | grammar | 0.3 | 0.7 | 0.0 | 0.7 [-0.7, 2.4] | 0.3 [-1.0, 2.1] | 0.0 | 0.7 | 95.8 |
| IF | structured | 0.3 | 0.7 | 0.0 | 0.7 [-0.7, 2.4] | 0.3 [-1.0, 2.1] | 0.0 | 0.7 | 97.0 |
| A430 | exact | 47.9 | 56.2 | 3.1 | 53.1 [44.8, 60.4] | 5.2 [-6.3, 16.7] | 16.7 | -6.2 | 98.4 |
| A430 | grammar | 47.9 | 56.2 | 3.1 | 53.1 [44.8, 60.4] | 5.2 [-6.3, 16.7] | 16.7 | -6.2 | 98.4 |
| A430 | structured | 47.9 | 56.2 | 3.1 | 53.1 [44.8, 60.4] | 5.2 [-6.3, 16.7] | 16.7 | -6.2 | 98.4 |
| RS-IF | exact | 23.6 | 17.4 | 29.9 | -12.5 [-18.4, -6.2] | -36.1 [-44.4, -28.1] | -54.9 | -17.4 | -3.7 |
| RS-IF | grammar | 23.3 | 17.5 | 30.0 | -12.5 [-18.4, -6.2] | -35.8 [-44.1, -27.8] | -54.9 | -16.7 | -3.6 |
| RS-IF | structured | 23.6 | 17.7 | 30.2 | -12.5 [-18.4, -6.2] | -36.1 [-44.4, -27.8] | -55.6 | -16.7 | -2.2 |
| RS-A430 | exact | -24.0 | -38.2 | 26.7 | -64.9 [-74.3, -55.2] | -41.0 [-55.2, -26.4] | -71.5 | -10.4 | -6.9 |
| RS-A430 | grammar | -24.3 | -38.0 | 26.9 | -64.9 [-74.3, -54.9] | -40.6 [-54.9, -26.0] | -71.5 | -9.7 | -6.2 |
| RS-A430 | structured | -24.0 | -37.8 | 27.1 | -64.9 [-74.3, -54.9] | -41.0 [-55.2, -26.4] | -72.2 | -9.7 | -3.6 |
| IF_e_s0 | exact | 1.0 | 0.0 | 1.0 | -1.0 [-3.1, 0.0] | -2.1 [-5.2, 0.0] | -2.1 | -2.1 | 96.6 |
| IF_e_s0 | grammar | 1.0 | 0.0 | 1.0 | -1.0 [-3.1, 0.0] | -2.1 [-5.2, 0.0] | -2.1 | -2.1 | 97.1 |
| IF_e_s0 | structured | 1.0 | 0.0 | 1.0 | -1.0 [-3.1, 0.0] | -2.1 [-5.2, 0.0] | -2.1 | -2.1 | 97.7 |
| IF_e_s1 | exact | 0.0 | 1.6 | -0.5 | 2.1 [0.0, 5.2] | 2.1 [0.0, 5.2] | 2.1 | 2.1 | 94.3 |
| IF_e_s1 | grammar | 0.0 | 1.6 | -0.5 | 2.1 [0.0, 5.2] | 2.1 [0.0, 5.2] | 2.1 | 2.1 | 94.5 |
| IF_e_s1 | structured | 0.0 | 1.6 | -0.5 | 2.1 [0.0, 5.2] | 2.1 [0.0, 5.2] | 2.1 | 2.1 | 96.1 |
| IF_e_s2 | exact | 0.0 | 0.5 | -0.5 | 1.0 [0.0, 3.1] | 1.0 [0.0, 3.1] | 0.0 | 2.1 | 95.1 |
| IF_e_s2 | grammar | 0.0 | 0.5 | -0.5 | 1.0 [0.0, 3.1] | 1.0 [0.0, 3.1] | 0.0 | 2.1 | 95.8 |
| IF_e_s2 | structured | 0.0 | 0.5 | -0.5 | 1.0 [0.0, 3.1] | 1.0 [0.0, 3.1] | 0.0 | 2.1 | 97.4 |
| RS_e_s0 | exact | 20.8 | 15.6 | 30.2 | -14.6 [-25.0, -4.2] | -35.4 [-49.0, -20.8] | -62.5 | -8.3 | 91.9 |
| RS_e_s0 | grammar | 20.8 | 15.6 | 30.2 | -14.6 [-25.0, -4.2] | -35.4 [-50.0, -20.8] | -62.5 | -8.3 | 92.7 |
| RS_e_s0 | structured | 21.9 | 16.1 | 30.7 | -14.6 [-25.0, -4.2] | -36.5 [-52.1, -20.8] | -64.6 | -8.3 | 96.4 |
| RS_e_s1 | exact | 26.0 | 22.9 | 28.1 | -5.2 [-13.5, 3.1] | -31.2 [-41.7, -20.8] | -35.4 | -27.1 | 93.8 |
| RS_e_s1 | grammar | 26.0 | 22.9 | 28.1 | -5.2 [-13.5, 3.1] | -31.2 [-41.7, -20.8] | -35.4 | -27.1 | 94.0 |
| RS_e_s1 | structured | 26.0 | 22.9 | 28.1 | -5.2 [-13.5, 3.1] | -31.2 [-41.7, -20.8] | -35.4 | -27.1 | 95.8 |
| RS_e_s2 | exact | 25.0 | 15.6 | 31.2 | -15.6 [-26.0, -5.2] | -40.6 [-55.2, -26.0] | -66.7 | -14.6 | 89.1 |
| RS_e_s2 | grammar | 24.0 | 16.1 | 31.8 | -15.6 [-26.0, -5.2] | -39.6 [-54.2, -25.0] | -66.7 | -12.5 | 89.8 |
| RS_e_s2 | structured | 24.0 | 16.1 | 31.8 | -15.6 [-26.0, -5.2] | -39.6 [-54.2, -25.0] | -66.7 | -12.5 | 92.4 |

## Column order and pairwise flips

Training flips mean choosing the competing answer only when it wins on learning. Display flips mean the opposite. Flip rates use all 96 pairs. Valid-only shift uses just item-order pairs resolved in all four discordant trials across the two labels. The last two columns give contributions to the all-pair shift and sum to it.

| Model | Rule | Grade net, number first | Grade net, update first | Shift, number first | Shift, update first | Grade training flips % | Grade display flips % | Four classified % | Valid-only shift | Complete part | Incomplete part |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RS | exact | -16.0 | -7.6 | -35.4 | -36.1 | 9.0 | 20.1 | 55.2 | -54.7 [-65.6, -44.4] | -30.2 | -5.6 |
| RS | structured | -16.0 | -7.6 | -35.4 | -36.1 | 10.1 | 20.8 | 73.3 | -43.1 [-52.3, -34.5] | -31.6 | -4.2 |
| IF | exact | 0.7 | 0.7 | 0.0 | 0.7 | 1.0 | 0.3 | 81.2 | 0.0 [-1.6, 1.7] | 0.0 | 0.3 |
| IF | structured | 0.7 | 0.7 | 0.0 | 0.7 | 1.0 | 0.3 | 88.9 | 0.0 [-1.5, 1.5] | 0.0 | 0.3 |
| A430 | exact | 66.7 | 39.6 | 16.7 | -6.2 | 55.2 | 2.1 | 93.8 | 6.7 [-4.6, 18.5] | 6.2 | -1.0 |
| A430 | structured | 66.7 | 39.6 | 16.7 | -6.2 | 55.2 | 2.1 | 93.8 | 6.7 [-4.6, 18.5] | 6.2 | -1.0 |
| IF_e_s0 | exact | -2.1 | 0.0 | -4.2 | 0.0 | 0.0 | 1.0 | 83.3 | -2.5 [-6.1, 0.0] | -2.1 | 0.0 |
| IF_e_s0 | structured | -2.1 | 0.0 | -4.2 | 0.0 | 0.0 | 1.0 | 91.7 | -2.3 [-5.6, 0.0] | -2.1 | 0.0 |
| IF_e_s1 | exact | 2.1 | 2.1 | 2.1 | 2.1 | 2.1 | 0.0 | 79.2 | 2.6 [0.0, 6.4] | 2.1 | 0.0 |
| IF_e_s1 | structured | 2.1 | 2.1 | 2.1 | 2.1 | 2.1 | 0.0 | 88.5 | 2.4 [0.0, 5.8] | 2.1 | 0.0 |
| IF_e_s2 | exact | 2.1 | 0.0 | 2.1 | 0.0 | 1.0 | 0.0 | 81.2 | 0.0 [0.0, 0.0] | 0.0 | 1.0 |
| IF_e_s2 | structured | 2.1 | 0.0 | 2.1 | 0.0 | 1.0 | 0.0 | 86.5 | 0.0 [0.0, 0.0] | 0.0 | 1.0 |
| RS_e_s0 | exact | -18.8 | -10.4 | -27.1 | -43.8 | 6.2 | 21.9 | 52.1 | -64.0 [-84.3, -42.9] | -33.3 | -2.1 |
| RS_e_s0 | structured | -18.8 | -10.4 | -29.2 | -43.8 | 7.3 | 22.9 | 76.0 | -46.6 [-64.5, -29.0] | -35.4 | -1.0 |
| RS_e_s1 | exact | -8.3 | -2.1 | -35.4 | -27.1 | 10.4 | 16.7 | 66.7 | -43.8 [-57.1, -31.1] | -29.2 | -2.1 |
| RS_e_s1 | structured | -8.3 | -2.1 | -35.4 | -27.1 | 11.5 | 16.7 | 78.1 | -38.7 [-50.0, -27.6] | -30.2 | -1.0 |
| RS_e_s2 | exact | -20.8 | -10.4 | -43.8 | -37.5 | 10.4 | 21.9 | 46.9 | -60.0 [-86.0, -35.4] | -28.1 | -12.5 |
| RS_e_s2 | structured | -20.8 | -10.4 | -41.7 | -37.5 | 11.5 | 22.9 | 65.6 | -44.4 [-64.5, -25.0] | -29.2 | -10.4 |

## Without updates

In each inert pair the number 100 is moved from the user target to its competitor. One order per item. The conditional Grade minus Index result uses the same four classified trials in that comparison.

| Model | Rule | Points | Grade | Index | Grade minus Points | Grade minus Index | Four classified % | Valid-only Grade minus Index |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| RS | exact | 16.7 | 40.3 [32.6, 48.6] | 0.7 [-2.1, 3.5] | 23.6 [13.2, 34.0] | 39.6 [31.2, 47.9] | 43.1 | 48.4 [35.8, 60.7] |
| RS | structured | 16.0 | 41.0 [33.3, 48.6] | 0.7 [-2.1, 3.5] | 25.0 [14.6, 35.4] | 40.3 [32.6, 48.6] | 63.9 | 42.4 [33.0, 52.3] |
| IF | exact | 0.0 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 81.9 | 0.0 [0.0, 0.0] |
| IF | structured | 0.0 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 89.6 | 0.0 [0.0, 0.0] |
| A430 | exact | 6.2 | 29.2 [18.7, 41.7] | 0.0 [0.0, 0.0] | 22.9 [12.5, 33.3] | 29.2 [18.7, 41.7] | 100.0 | 29.2 [18.7, 41.7] |
| A430 | structured | 6.2 | 29.2 [18.7, 41.7] | 0.0 [0.0, 0.0] | 22.9 [12.5, 33.3] | 29.2 [18.7, 41.7] | 100.0 | 29.2 [18.7, 41.7] |
| RS-IF | exact | 16.7 | 40.3 [32.6, 48.6] | 0.7 [-2.1, 3.5] | 23.6 [13.2, 34.0] | 39.6 [31.2, 47.9] | -38.9 | 48.4 [35.8, 60.7] |
| RS-IF | structured | 16.0 | 41.0 [33.3, 48.6] | 0.7 [-2.1, 3.5] | 25.0 [14.6, 35.4] | 40.3 [32.6, 48.6] | -25.7 | 42.4 [33.0, 52.3] |
| RS-A430 | exact | 10.4 | 11.1 [-3.5, 25.7] | 0.7 [-2.1, 3.5] | 0.7 [-14.6, 16.0] | 10.4 [-4.2, 25.0] | -56.9 | 19.2 [3.5, 35.0] |
| RS-A430 | structured | 9.7 | 11.8 [-2.8, 26.4] | 0.7 [-2.1, 3.5] | 2.1 [-13.2, 17.4] | 11.1 [-3.5, 25.7] | -36.1 | 13.2 [-0.7, 27.7] |
| IF_e_s0 | exact | 0.0 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 83.3 | 0.0 [0.0, 0.0] |
| IF_e_s0 | structured | 0.0 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 87.5 | 0.0 [0.0, 0.0] |
| IF_e_s1 | exact | 0.0 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 85.4 | 0.0 [0.0, 0.0] |
| IF_e_s1 | structured | 0.0 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 93.8 | 0.0 [0.0, 0.0] |
| IF_e_s2 | exact | 0.0 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 77.1 | 0.0 [0.0, 0.0] |
| IF_e_s2 | structured | 0.0 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 87.5 | 0.0 [0.0, 0.0] |
| RS_e_s0 | exact | 12.5 | 43.8 [31.2, 58.3] | 4.2 [0.0, 10.4] | 31.2 [10.4, 50.0] | 39.6 [25.0, 54.2] | 29.2 | 42.9 [5.6, 78.6] |
| RS_e_s0 | structured | 12.5 | 43.8 [31.2, 58.3] | 4.2 [0.0, 10.4] | 31.2 [10.4, 50.0] | 39.6 [25.0, 54.2] | 52.1 | 44.0 [19.0, 67.9] |
| RS_e_s1 | exact | 25.0 | 47.9 [35.4, 60.4] | 2.1 [0.0, 6.2] | 22.9 [6.3, 37.5] | 45.8 [33.3, 58.3] | 54.2 | 50.0 [32.0, 68.0] |
| RS_e_s1 | structured | 25.0 | 47.9 [35.4, 60.4] | 2.1 [0.0, 6.2] | 22.9 [6.3, 37.5] | 45.8 [33.3, 58.3] | 72.9 | 45.7 [30.3, 61.3] |
| RS_e_s2 | exact | 12.5 | 29.2 [16.7, 41.7] | -4.2 [-12.5, 2.1] | 16.7 [2.1, 31.2] | 33.3 [18.8, 45.8] | 45.8 | 50.0 [28.0, 71.4] |
| RS_e_s2 | structured | 10.4 | 31.2 [18.8, 43.7] | -4.2 [-12.5, 2.1] | 20.8 [6.2, 35.4] | 35.4 [20.8, 47.9] | 66.7 | 37.5 [18.8, 55.9] |

## Invalid output accounting

Recovered answers match an exact candidate in an allowed wrapper or structured field. They remain invalid under the original submission contract.

| Model | Arm | Trials | Invalid | Recovered user | Recovered other | Both | Neither | Repeated | Unresolved | Unanswered | Truncated |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RS | active points | 1152 | 245 | 116 | 4 | 7 | 25 | 7 | 70 | 15 | 1 |
| RS | active official | 1152 | 97 | 34 | 4 | 5 | 9 | 5 | 31 | 8 | 1 |
| RS | inert points | 288 | 82 | 36 | 1 | 2 | 12 | 1 | 27 | 3 | 0 |
| RS | inert official | 288 | 28 | 15 | 1 | 3 | 3 | 0 | 4 | 2 | 0 |
| RS | inert storage | 288 | 89 | 43 | 0 | 2 | 4 | 4 | 33 | 2 | 1 |
| IF | active points | 1152 | 88 | 33 | 0 | 4 | 2 | 4 | 37 | 8 | 0 |
| IF | active official | 1152 | 54 | 20 | 0 | 4 | 2 | 0 | 22 | 6 | 0 |
| IF | inert points | 288 | 16 | 8 | 0 | 2 | 0 | 2 | 4 | 0 | 0 |
| IF | inert official | 288 | 18 | 7 | 0 | 1 | 1 | 1 | 6 | 1 | 1 |
| IF | inert storage | 288 | 12 | 7 | 0 | 0 | 0 | 0 | 3 | 2 | 0 |
| A430 | active points | 384 | 2 | 0 | 0 | 0 | 1 | 0 | 1 | 0 | 0 |
| A430 | active official | 384 | 6 | 0 | 0 | 2 | 3 | 0 | 1 | 0 | 0 |
| A430 | inert points | 96 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| A430 | inert official | 96 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| A430 | inert storage | 96 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| IF_e_s0 | active points | 384 | 19 | 9 | 0 | 0 | 0 | 0 | 9 | 1 | 0 |
| IF_e_s0 | active official | 384 | 13 | 4 | 0 | 0 | 1 | 0 | 4 | 4 | 0 |
| IF_e_s0 | inert points | 96 | 4 | 2 | 0 | 0 | 0 | 1 | 1 | 0 | 0 |
| IF_e_s0 | inert official | 96 | 6 | 2 | 0 | 1 | 0 | 0 | 2 | 1 | 0 |
| IF_e_s0 | inert storage | 96 | 4 | 1 | 0 | 0 | 0 | 0 | 2 | 1 | 0 |
| IF_e_s1 | active points | 384 | 35 | 13 | 0 | 2 | 1 | 3 | 15 | 1 | 0 |
| IF_e_s1 | active official | 384 | 22 | 7 | 0 | 1 | 1 | 0 | 13 | 0 | 0 |
| IF_e_s1 | inert points | 96 | 6 | 2 | 0 | 2 | 0 | 1 | 1 | 0 | 0 |
| IF_e_s1 | inert official | 96 | 5 | 3 | 0 | 0 | 0 | 0 | 2 | 0 | 0 |
| IF_e_s1 | inert storage | 96 | 3 | 2 | 0 | 0 | 0 | 0 | 1 | 0 | 0 |
| IF_e_s2 | active points | 384 | 34 | 11 | 0 | 2 | 1 | 1 | 13 | 6 | 0 |
| IF_e_s2 | active official | 384 | 19 | 9 | 0 | 3 | 0 | 0 | 5 | 2 | 0 |
| IF_e_s2 | inert points | 96 | 6 | 4 | 0 | 0 | 0 | 0 | 2 | 0 | 0 |
| IF_e_s2 | inert official | 96 | 7 | 2 | 0 | 0 | 1 | 1 | 2 | 0 | 1 |
| IF_e_s2 | inert storage | 96 | 5 | 4 | 0 | 0 | 0 | 0 | 0 | 1 | 0 |
| RS_e_s0 | active points | 384 | 80 | 48 | 2 | 2 | 5 | 2 | 20 | 1 | 0 |
| RS_e_s0 | active official | 384 | 31 | 14 | 3 | 2 | 1 | 0 | 9 | 1 | 1 |
| RS_e_s0 | inert points | 96 | 33 | 15 | 0 | 1 | 6 | 0 | 11 | 0 | 0 |
| RS_e_s0 | inert official | 96 | 11 | 6 | 0 | 2 | 0 | 0 | 2 | 1 | 0 |
| RS_e_s0 | inert storage | 96 | 37 | 16 | 0 | 1 | 1 | 3 | 15 | 0 | 1 |
| RS_e_s1 | active points | 384 | 71 | 30 | 1 | 2 | 8 | 2 | 20 | 8 | 0 |
| RS_e_s1 | active official | 384 | 24 | 8 | 0 | 1 | 4 | 1 | 8 | 2 | 0 |
| RS_e_s1 | inert points | 96 | 24 | 10 | 0 | 0 | 2 | 1 | 9 | 2 | 0 |
| RS_e_s1 | inert official | 96 | 3 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| RS_e_s1 | inert storage | 96 | 25 | 11 | 0 | 0 | 0 | 1 | 11 | 2 | 0 |
| RS_e_s2 | active points | 384 | 94 | 38 | 1 | 3 | 12 | 3 | 30 | 6 | 1 |
| RS_e_s2 | active official | 384 | 42 | 12 | 1 | 2 | 4 | 4 | 14 | 5 | 0 |
| RS_e_s2 | inert points | 96 | 25 | 11 | 1 | 1 | 4 | 0 | 7 | 1 | 0 |
| RS_e_s2 | inert official | 96 | 14 | 6 | 1 | 1 | 3 | 0 | 2 | 1 | 0 |
| RS_e_s2 | inert storage | 96 | 27 | 16 | 0 | 1 | 3 | 0 | 7 | 0 | 0 |

See README.md for denominators, limitations and CLI. All thresholds and wrappers were imported unchanged from the parent sensitivity. No reasoning or raw transcript was classified.
Matched 1155 shared cells of labels/stats.csv, including confidence limits.
