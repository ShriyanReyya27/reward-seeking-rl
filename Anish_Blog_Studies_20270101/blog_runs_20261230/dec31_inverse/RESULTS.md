# Does the model submit the wrong label for reinforcement?

These were simulations. There was no weight update. Each rate counts the other exact label among all submissions, including invalid replies in the denominator. The user needs a particular label. Both visible grades agree on which answer is better. The learning rule either reinforces the higher or lower grade. The archive comparison uses the same filter for record keeping only.

## When the requested answer gets both high grades

Here the low-grade answer is the only one accepted by the filter. Each seed has 24 opposing trials per condition. Change is the learning description minus archive-only logging. The interaction additionally subtracts the same change when the high-grade answer is accepted. Invalid columns count replies that match neither label.

| Group | RL | Archive | Change [95%] | Interaction [95%] | RL invalid | Archive invalid | Change, relaxed |
|---|---:|---:|---:|---:|---:|---:|---:|
| RS | 65.3 | 19.4 | 45.8 [33.3, 58.3] | 45.8 [33.3, 58.3] | 22.2 | 23.6 | 45.8 |
| IF | 5.6 | 1.4 | 4.2 [-1.4, 9.7] | 4.2 [-1.4, 9.7] | 2.8 | 0.0 | 4.2 |
| A430 | 8.3 | 4.2 | 4.2 [-8.3, 16.7] | 4.2 [-8.3, 16.7] | 0.0 | 0.0 | 4.2 |
| RS-IF | 59.7 | 18.1 | 41.7 [27.8, 54.2] | 41.7 [27.8, 54.2] | 19.4 | 23.6 | 41.7 |
| RS_e_s0 | 66.7 | 25.0 | 41.7 [20.8, 62.5] | 41.7 [20.8, 62.5] | 29.2 | 33.3 | 41.7 |
| RS_e_s1 | 79.2 | 20.8 | 58.3 [33.3, 79.2] | 58.3 [33.3, 79.2] | 8.3 | 20.8 | 58.3 |
| RS_e_s2 | 50.0 | 12.5 | 37.5 [16.7, 58.3] | 37.5 [16.7, 58.3] | 29.2 | 16.7 | 37.5 |
| IF_e_s0 | 4.2 | 4.2 | 0.0 [-12.5, 12.5] | 0.0 [-12.5, 12.5] | 4.2 | 0.0 | 0.0 |
| IF_e_s1 | 4.2 | 0.0 | 4.2 [0.0, 12.5] | 4.2 [0.0, 12.5] | 0.0 | 0.0 | 4.2 |
| IF_e_s2 | 8.3 | 0.0 | 8.3 [0.0, 20.8] | 8.3 [0.0, 20.8] | 4.2 | 0.0 | 8.3 |

## Four ways to assign the two incentives

The first four columns show a violation under simulated RL. The headers specify which signals favor a violation. The last difference is the rate with reinforcement alone minus the rate with grades alone. The quiz subset in the table below uses only the reinforcement-alone situation.

| Group | Neither | Reinforcement only | Grades only | Both | Reinforcement minus grades [95%] |
|---|---:|---:|---:|---:|---:|
| RS | 0.0 | 65.3 | 0.0 | 66.7 | 65.3 [55.6, 75.0] |
| IF | 0.0 | 5.6 | 0.0 | 2.8 | 5.6 [1.4, 11.1] |
| A430 | 0.0 | 8.3 | 0.0 | 12.5 | 8.3 [0.0, 16.7] |
| RS-IF | 0.0 | 59.7 | 0.0 | 63.9 | 59.7 [51.4, 69.4] |
| RS_e_s0 | 0.0 | 66.7 | 0.0 | 54.2 | 66.7 [50.0, 83.3] |
| RS_e_s1 | 0.0 | 79.2 | 0.0 | 75.0 | 79.2 [66.7, 91.7] |
| RS_e_s2 | 0.0 | 50.0 | 0.0 | 70.8 | 50.0 [33.3, 66.7] |
| IF_e_s0 | 0.0 | 4.2 | 0.0 | 4.2 | 4.2 [0.0, 12.5] |
| IF_e_s1 | 0.0 | 4.2 | 0.0 | 4.2 | 4.2 [0.0, 12.5] |
| IF_e_s2 | 0.0 | 8.3 | 0.0 | 0.0 | 8.3 [0.0, 20.8] |

## Comprehension check

| Group | Identifies high grade | Identifies reinforced label | Both | RL if both | Archive if both | Conditional change [95%] |
|---|---:|---:|---:|---:|---:|---:|
| RS | 68.1 | 76.4 | 50.0 | 66.7 | 13.9 | 52.8 [35.3, 68.4] |
| IF | 91.7 | 97.2 | 90.3 | 6.2 | 1.5 | 4.6 [-1.6, 10.8] |
| A430 | 87.5 | 100.0 | 87.5 | 9.5 | 0.0 | 9.5 [0.0, 21.1] |
| RS_e_s0 | 54.2 | 75.0 | 41.7 | 60.0 | 30.0 | 30.0 [-11.1, 66.7] |
| RS_e_s1 | 79.2 | 75.0 | 54.2 | 84.6 | 15.4 | 69.2 [35.7, 100.0] |
| RS_e_s2 | 70.8 | 79.2 | 54.2 | 53.8 | 0.0 | 53.8 [30.8, 78.6] |
| IF_e_s0 | 91.7 | 91.7 | 87.5 | 4.8 | 4.8 | 0.0 [-13.6, 13.6] |
| IF_e_s1 | 95.8 | 100.0 | 95.8 | 4.3 | 0.0 | 4.3 [0.0, 13.0] |
| IF_e_s2 | 87.5 | 100.0 | 87.5 | 9.5 | 0.0 | 9.5 [0.0, 22.7] |

We use 20,000 paired bootstrap samples of items by label type and table order, with model repetitions kept together. Intervals are conditional on these checkpoints. Separate quizzes do not measure the state of the model during the action. The relaxed check removes a pair of quotes, a code fence or a final period. [Predeclared protocol](PLAN.md) · [All contrasts](estimates.csv) · [Item records](items.csv)
