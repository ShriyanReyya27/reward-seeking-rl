# Learning-rate intervention

![Four reward curves](curves.png)

| Input matrix and learning rate | Start | Step 5 | Step 10 | Step 15 | Average reward | Average with valid finish |
|---|---:|---:|---:|---:|---:|---:|
| Fresh, standard | 19.1 | 18.8 | 18.8 | 25.0 | 19.85 | 19.79 |
| Document-trained, standard | 18.1 | 22.2 | 34.0 | 47.6 | 29.69 | 29.69 |
| Document-trained, rate ÷2.965 | 17.7 | 18.8 | 19.1 | 24.0 | 19.56 | 19.44 |
| Fresh, rate ×2.965 | 13.5 | 22.2 | 30.9 | 42.0 | 26.97 | 26.79 |

Percentages, three schedules per row. Average reward is trapezoidal AUC divided by 15 on the same 96 held-out prompts. We added six new runs to six archived reference runs. Each run used 32 prompts × 8 replies per update. Standard rate 4×10⁻⁵, fresh Adam, rank 8. The intervention changes the nominal learning rate before RL, while initial predicted probabilities are identical by construction. Different samples account for different observed starts. The second average requires a nonempty, finished response with exactly one closing marker.

| Average reward contrast, points | Schedule 10 | 11 | 12 | Pooled [task interval] |
|---|---:|---:|---:|---:|
| Trained minus fresh, standard rate | +4.69 | +14.93 | +9.90 | +9.84 [6.89, 12.79] |
| Slowed trained minus fresh | −0.17 | +0.69 | −1.39 | −0.29 [−2.84, 2.37] |
| Accelerated fresh minus trained | +1.74 | −5.90 | −3.99 | −2.72 [−5.96, 0.58] |
| Accelerated fresh minus fresh | +6.42 | +9.03 | +5.90 | +7.12 [4.63, 9.72] |

**The correction worked better in one direction.** The slowed adapter landed within our prespecified ±5-point band. In the opposite direction, raising the fresh rate recovered about 72% of the original point-estimated gap. Its interval extends to −5.96, so we cannot claim two-way equivalence. Both residuals were similar when requiring valid finishes, −0.35 and −2.89. These two residual comparisons use 97.5% task intervals. Other rows use 95%. We paired all prompts, averaged over the three schedules, then resampled prompts 20,000 times. The intervals describe variation across tasks for this document history and these runs.

The accelerated fresh arm started 4.51 points below its reference by sampling variation. Its gain was +28.47 against +29.51. Subtracting observed starts changes its average residual from −2.72 to +1.79 [−3.59, +7.75]. That sensitivity highlights baseline noise and does not supersede the specified level comparison. Only the accelerated fresh run showed any truncation in the held-out average, 0.17%. The bank is held out by prompt, with extensive topic overlap. We have yet to test an independent reward family or multiple document-training histories at this scale.

[Plan](PLAN.md) · [Run-by-run CSV](rates.csv) · [Pairwise estimates](differences.csv) · [Verification log](verified.out)
