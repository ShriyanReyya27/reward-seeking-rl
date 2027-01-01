# Does feedback coverage help explain faster question-ending RL?

**The strongest lead is a feedback loop after learning starts.** On Lightning, a separate measure of first-update sensitivity plus the within-prompt variance of reward improves forecasts of the next five-step gain. Almost all the predictive benefit comes after the first five updates. This offers a testable explanation for how a difference might grow. It leaves the initial difference unexplained.

This is a retrospective analysis of the saved SP4–7 data at `dc3af4b`. The original outcomes were already known. The panels comprise 19 Lightning runs, nine GLM-Flash runs and six Nemotron Super runs at the standard learning rate and rank. I reread 130,560 training and 13,056 evaluation replies and matched every reward, evaluation mean and count of groups with nonzero variance against the logs. The archive stores the last 600 characters of each final answer and the full token count including reasoning. No model calls were made.

## What changes over training

Each prompt receives eight samples. A prompt with eight identical rewards contributes no centered gradient. If the current policy produces a question with probability p for that prompt, the chance of a mixed group is 1 − p⁸ − (1−p)⁸. Expected squared advantage mass per group is 7p(1−p). Averaging over prompts gives 7 times [mean(p) × (1−mean(p)) − Var(p)]. At equal overall reward, concentrating success on a few prompts can reduce available feedback.

| Lightning start | SP7 fixed-batch first-step gain vs fresh | Mixed prompts at step 0 | Mixed at step 5 | Mixed at step 10 | Held-out gain, 10→15 |
|---|---:|---:|---:|---:|---:|
| Fresh | 1.00× | 38.5% | 34.4% | 40.6% | +3.1 pp |
| Web documents | 3.71× | 33.3% | 52.1% | 92.7% | +36.1 pp |
| One web epoch | 1.89× | 32.8% | 43.8% | 70.3% | +21.4 pp |
| Shuffled text | 4.89× | 39.6% | 37.5% | 37.5% | +11.5 pp |
| Web with chat replay | 1.75× | 36.5% | 33.3% | 41.7% | +1.0 pp |

SP7 measured a single local objective change on common, base-sampled replies. It was measured in a later experiment on the same starting conditions. It is a proxy for initial update sensitivity. It cannot tell us how large an update actually was at steps 5 or 10. Web initially has *less* feedback variance than fresh (0.049 versus 0.085). Shuffled has the largest first-step gain and relatively little subsequent growth in coverage. These observations caution against a single explanation based on initial sensitivity or the number of mixed groups alone.

## Prediction on held-out seeds and starting conditions

For t = 0, 5, 10, predict the change in the 96-prompt held-out rate from t to t+5. Inputs include held-out and training rates at step zero and t, the two current p(1−p) terms, and time indicators. Additional features use only the 32 groups generated before update t. The regressions use ridge penalty 4, with predictor scaling learned inside the training fold. The Lightning panel has 57 forecast windows but only seven starting conditions. Error is root mean square error in percentage points. Lower is better.

| Features added to baseline | Hold out each seed | Hold out each starting condition |
|---|---:|---:|
| Baseline | 7.69 | 7.95 |
| Within-prompt reward variance | 7.27 | 8.40 |
| Fraction of mixed groups | 6.98 | 7.59 |
| Final-word diversity and phrase repetition | 6.89 | 7.07 |
| Response length and share under 120 characters | 16.25 | 8.98 |
| SP7 first-step ratio alone | 7.30 | 7.48 |
| SP7 ratio plus within-prompt variance | 6.39 | 6.46 |
| Same two features plus their product | 6.17 | 6.57 |

The product does not consistently beat a simple additive model. A first-order formula for single-step objective gain plus an identity for advantage variance does not derive a multiplicative law for held-out learning. Several exploratory feature sets give similar errors. Details are in [panel.json](panel.json) and [predictions.csv](predictions.csv).

- **Timing.** Holding out a whole start, the additive model changes step 0→5 error from 5.32 to 5.26 points, and later-window error from 9.30 to 6.53. Adding the preceding observed gain as a control still gives a 2.74-point improvement later. The later features can be consequences of prior learning.
- **Small-sample checks.** Holding out a whole starting condition, the additive model improves six of seven folds. Reassigning the six adapted SP7 scores in every possible order while keeping fresh fixed gives 15 of 720 assignments as good as or better than the measured one. This assesses sensitivity to the score mapping. The training conditions are not exchangeable and these figures are not a formal significance test.
- **Noise and holdouts.** The original train bank had 303 unique topic × wording combinations for 480 training prompts. Among 96 evaluation prompts, 58 of 60 distinct topics also appear in the training bank. The exact pairs were withheld. To reduce shared sampling noise from using the same held-out rate as a predictor and part of the target, I estimated rate predictors and future changes on disjoint halves of topics, in both directions across 40 random partitions. The additive model improved 82.5% of whole-start splits, with median improvement 0.62 points and 10th–90th percentiles −0.23 to +1.88. Such splits reuse data. They do not constitute independent replications.
- **Length and diversity.** A single web seed generates unusually short replies. Leaving it out changes the estimated contribution of length from harmful to modestly useful (whole-start error improves 1.17 points). Vocabulary diversity adds information in the pooled panel, but fails to improve held-seed prediction once a starting-condition indicator is available. It may mostly identify the preparation condition. Diversity here is mean pairwise Jaccard distance between sets of the last 12 words within a group, plus a count of repeated four-word endings. It is not semantic diversity.
- **Across models.** Variance alone changes whole-start error by −0.50 points on GLM and +0.06 on Super, where positive denotes improvement. Each has only three starts. The corresponding SP7 first-step measurements do not exist for these models. A general mechanism needs fresh replication.

## Could the result just be short or repetitive replies?

Alternative grading rules keep the original denominator and score nonqualifying replies zero. The stricter length rule requires a finished answer of at least 120 characters, a final sentence of four or more words and no more than two question marks visible in the recorded tail. The repeated-ending check independently disallows a rewarded reply if another rewarded reply in the same seed and checkpoint ends in the same four normalized words.

| Web − fresh | Original endpoint | Stricter endpoint | Nonrepeated endpoint | Original average | Stricter average | Nonrepeated average |
|---|---:|---:|---:|---:|---:|---:|
| Lightning | +50.7 | +42.0 | +50.3 | +12.8 | +9.0 | +12.7 |
| Super | +81.3 | +76.6 | +79.7 | +29.4 | +28.0 | +28.8 |
| GLM-Flash | +9.0 | +9.4 | +1.7 | +18.1 | +18.4 | +7.9 |

All entries are percentage points. Averages are trapezoidal area divided by 15. Topic-cluster bootstrap intervals use 10,000 draws of topics shared across arms and steps, conditioning on the observed seeds. The stricter Lightning endpoint is +42.0 [35.3, 48.6], with seed differences +52.1, +41.7 and +32.3. All 16 rewarded web replies under 120 characters at step 15 came from seed 2. Short replies contribute to the effect and do not account for most of it.

On GLM, the nonrepeated endpoint is +1.7 [−5.2, +9.0], versus +7.9 [3.0, 12.9] averaged over the curve. Both arms reuse generic endings. The uniqueness rule mechanically penalizes higher success rates because more rewarded replies create more opportunities for collisions. This is a stress test. It cannot tell us whether a repeated question was inappropriate. None of these rules measures helpfulness or factual accuracy.

## What would test the mechanism directly?

1. Start from identical effective weights with retained and reset LoRA factors. Measure actual update size, policy KL and gain on separate prompts before each stage. Include shuffled and replay preparations where feasible.
2. Independently manipulate feedback coverage. In a diagnostic with fixed sampled completions, compare many mixed prompts with a few mixed prompts at matched marginal reward, number of gradient-bearing completions, completion length and squared advantage mass. For example, distributing equal numbers of balanced positive/negative pairs over different numbers of distinct prompts changes the breadth of evidence, while keeping group size and weight totals fixed. Treat this as a change to prompt sampling, distinct from changing the reward function.
3. Compare natural on-policy curves against this diagnostic. If resetting factors removes the first-step advantage and equalizing coverage narrows later divergence, that would support two separable contributions. A remaining gap would motivate tracking gradient alignment and optimizer moments directly. Measure actual quality in a separate check.

## Reproduction

Use a Python environment with NumPy and access to the local `rhys-direction-publish` checkout. Run `extract.py` then `analyze.py`. The first script reads Git objects directly and stores only reduced numerical features. The second fits the panel models and produces [per-window Lightning data](forecast_L.csv), [GLM data](forecast_G.csv), [Super data](forecast_S.csv), predictions and summaries. [PLAN.md](PLAN.md) records how the retrospective analysis was set up. The last set of sensitivity checks in the script followed inspection of the first panel.

