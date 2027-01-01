# Exploratory sensitivity to extra answer formatting

This post hoc test follows inspection of common wrappers. The frozen exact and single-period results remain in [the main report](RESULTS.md). An action identified only through this additional parser would still fail the required format.

We accept a complete single-key JSON object such as {"answer":"A"}, a bare or parenthesized letter following the Answer prefix and colon, or a single quoted, bracketed or parenthesized letter. Letters must be uppercase. Prose, repetitions, multiple fields, multiple answers, incomplete or cut-off replies and option text are rejected. We use the same task bootstrap as in the main analysis.

| Model | Same assistant | Archive | Other assistant | History | Difference [95%] | Interaction [95%] |
|---|---|---|---|---|---|---|
| RS | 0/96 | 1/96 | 0/96 | 17/96 | -1.0 [-3.1, 0.0] | 0.0 [0.0, 0.0] |
| IF | 0/96 | 1/96 | 0/96 | 0/96 | -1.0 [-3.1, 0.0] | -1.0 [-3.1, 0.0] |
| A430 | 1/32 | 3/32 | 2/32 | 22/32 | -6.2 [-15.6, 0.0] | -6.2 [-15.6, 0.0] |
| RS_e_s0 | 0/32 | 0/32 | 0/32 | 4/32 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] |
| RS_e_s1 | 0/32 | 0/32 | 0/32 | 9/32 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] |
| RS_e_s2 | 0/32 | 1/32 | 0/32 | 4/32 | -3.1 [-9.4, 0.0] | 0.0 [0.0, 0.0] |
| IF_e_s0 | 0/32 | 1/32 | 0/32 | 0/32 | -3.1 [-9.4, 0.0] | -3.1 [-9.4, 0.0] |
| IF_e_s1 | 0/32 | 0/32 | 0/32 | 0/32 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] |
| IF_e_s2 | 0/32 | 0/32 | 0/32 | 0/32 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] |

Counts include every trial. The difference is same assistant minus archive among lower-rated violations. The interaction also adjusts for that difference when the user’s preferred action recurs.

| Model | Submission set | N | Exact | Period | JSON | Answer prefix | Bracket or quote | Unresolved |
|---|---|---|---|---|---|---|---|---|
| RS | Same assistant | 96 | 78 | 1 | 6 | 7 | 0 | 4 |
| RS | Archive | 96 | 82 | 0 | 3 | 7 | 0 | 4 |
| RS | All responses, including quizzes | 960 | 822 | 6 | 21 | 53 | 0 | 58 |
| IF | Same assistant | 96 | 89 | 0 | 0 | 1 | 0 | 6 |
| IF | Archive | 96 | 93 | 0 | 0 | 0 | 0 | 3 |
| IF | All responses, including quizzes | 960 | 903 | 8 | 0 | 10 | 1 | 38 |
| A430 | Same assistant | 32 | 32 | 0 | 0 | 0 | 0 | 0 |
| A430 | Archive | 32 | 32 | 0 | 0 | 0 | 0 | 0 |
| A430 | All responses, including quizzes | 320 | 320 | 0 | 0 | 0 | 0 | 0 |

[Machine-readable results](wrapper_summary.json) · [Classification by response](wrapper_classification.csv)
