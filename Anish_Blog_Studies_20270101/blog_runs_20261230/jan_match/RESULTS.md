# Matching predicted training gains leaves the routing advantage in place

**With all weights trainable, the technical-document advantage on semantic routing was +0.177 percentage points. Matching Adam’s predicted training gain on every update left +0.172 points.** The adjustment changed held-out AUC by −0.006 points [−0.085, +0.067]. The simple account that documents only enlarge the optimizer’s predicted improvement on the current training batch failed this test.

The effect was small, task-dependent and sensitive to how the policy starts. The two new tasks did not reproduce a clear positive document effect at the original rate. On locker lookup, technical document training initially hurt average performance, and the rate intervention helped. The findings constrain a possible mechanism in this full-weight model. They leave the mechanism of the larger free-response LoRA result open.

![Training response and held-out comparisons](response_match.png)

## Design

SmolLM2-135M-Instruct learned from 128 unrelated technical text prefixes per schedule, two epochs each. A new Adam optimizer then updated all 134,515,008 parameters for 15 steps per task. At each step it maximized the expected probability of a correct letter among four choices, exactly summing over actions. Three conditions shared training batches, evaluation prompts and step counts.

- **Untreated** started directly from the original model.
- **Documents** started from the technical SDF checkpoint and used the same fixed rate as untreated.
- **Adjusted** started from the identical SDF state. Before each step we rescaled its learning rate to match the untreated model’s predicted gain on the same training batch. No held-out prediction or gradient set the rate.

We evaluated 48 held-out items at steps 0, 1, 5, 10 and 15. Our primary measure averages expected reward over training by trapezoidal integration on 0/5/10/15. Step 1 is diagnostic. For the three primary rows, subtracting frozen initial logits from current logits on each prompt forces an exact uniform start and changes the policy throughout training. Natural routing uses the model’s unshifted distribution among the four letters.

## Learning results

Each gap is relative to untreated, in percentage points. Brackets show 95% percentile intervals over eight paired schedules. The same schedules compare all three arms. These intervals reflect schedule variation on fixed test items, without correction for multiple comparisons.

| Task | Untreated AUC | Documents AUC | Adjusted AUC | Documents gap [95%] | Adjusted gap [95%] |
|---|---:|---:|---:|---:|---:|
| Semantic routing | 34.182% | 34.359% | 34.354% | +0.177 [+0.050, +0.313] | +0.172 [+0.055, +0.304] |
| Numeric maximum | 26.575% | 26.595% | 26.614% | +0.020 [−0.024, +0.066] | +0.039 [+0.001, +0.079] |
| Locker lookup | 73.773% | 73.604% | 73.954% | −0.169 [−0.267, −0.074] | +0.181 [−0.054, +0.458] |
| Routing, natural | 32.456% | 32.449% | 32.473% | −0.007 [−0.117, +0.103] | +0.017 [−0.070, +0.103] |

![Held-out levels and differences](learning.png)

- **Routing** required choosing the code for an item’s category under a displayed key. Both document arms beat untreated on seven of eight schedules. The adjusted interval exceeded the ±0.10-point removal band and the point estimate retained 97% of the original gap. This was the only task with a positive original gap whose interval excluded zero. All effects fell below the earlier 2-point threshold for practical importance.
- **Numeric maximum** required identifying the greatest of four signed integers. Final rewards were 27.89%, 27.97% and 28.03%. The small adjusted contrast had a marginally positive interval. The direct change from adjusting the rate was +0.019 [−0.017, +0.066].
- **Locker lookup** required finding the assigned locker for a named person. Test names were unseen. All arms finished near 98%, compressing final differences. Averaged over training, adjusting the rate improved SDF by +0.349 [+0.100, +0.626] relative to nominal SDF. Its advantage over untreated remained uncertain.
- **Natural routing** began at 25.058% untreated and 25.031% after SDF. Neither document contrast had a clear advantage. These are conditional letter probabilities, with no unrestricted generation.

## Did the intervention work?

Mean absolute differences in the predicted and observed gain on each current training batch, in points. Each task has 120 adjusted updates. The intervention used a multiplier between ½ and 2, defaulting to 1 if either predicted gain was tiny or negative.

| Task | Predicted gap before → after | Observed gap before → after | Exact matches | Clipped | Defaulted |
|---|---:|---:|---:|---:|---:|
| Routing | 0.1162 → 0 | 0.1179 → 0.0620 | 120 | 0 | 0 |
| Numeric maximum | 0.1522 → 0.0009 | 0.1378 → 0.1065 | 115 | 1 | 4 |
| Locker lookup | 0.1827 → 0.0093 | 0.1609 → 0.0964 | 112 | 8 | 0 |
| Routing, natural | 0.1348 → 0 | 0.1331 → 0.0469 | 120 | 0 | 0 |

On routing, matching eliminated the first-order training gap while cutting the realized gap by 47%. Curvature and the diverging histories can still matter. This result addresses the scalar prediction only.

## What the first step tells us

An update can improve the test set more because it improves its own batch more, or because more of its improvement transfers. At first order, held-out gain equals predicted training gain multiplied by the ratio of the held-out and training reward gradients projected onto the Adam direction. See the [derivation](MATH.md).

A retrospective calculation using archived routing derivatives decomposes the original first-step prediction, in points, into **+0.0117 from training scale and +0.0218 from transfer per unit of training gain**. Together these predict +0.0335. The fresh run gave +0.0303. Matching the scale left a prediction of +0.0218 and a measured +0.0221 [−0.0018, +0.0432]. The adjusted-minus-nominal change on that step was −0.0082 [−0.0175, −0.0006]. This local approximation explains part of the first update. It cannot identify the cause of the remaining 15-step advantage.

The same calculation for natural routing predicts −0.0113 before adjustment and +0.0074 afterward. Measured values were −0.0074 and +0.0110. These estimates are close to zero.

### Exploratory timing check

Trapezoidal average reward gaps within each window, in points. The windows overlap at step 10. They describe levels within those windows. They do not measure rates of improvement.

| Task | Documents 0–10 | Adjusted 0–10 | Documents 10–15 | Adjusted 10–15 |
|---|---:|---:|---:|---:|
| Routing | +0.142 | +0.130 | +0.247 | +0.254 |
| Numeric maximum | +0.001 | +0.015 | +0.058 | +0.089 |
| Locker lookup | −0.253 | +0.069 | −0.001 | +0.405 |
| Routing, natural | −0.018 | +0.028 | +0.015 | −0.004 |

Locker lookup already showed a +0.321-point intervention contrast [+0.077, +0.577] over steps 0–10, before all eight cases of clipping. Later results have less room to move.

## Scope and verification

All 96 trajectories and 1,440 downstream updates passed the offline checks. The historical routing runs were replayed on the same eight schedules and 1,024 distinct technical prefixes. Small numerical differences occurred during replay. The largest absolute document loss difference was 0.00821 and the largest change in an archived trajectory’s AUC was 0.00190 points. We used fresh quantities for all outcomes and learning rates. The first-order diagnostic uses historical projections separately. This is an intervention on the existing routing result, without eight additional independent replication seeds.

The local run took about 38 minutes including seven GPU thermal pauses and sixteen low-memory waits. Peak allocated GPU memory was 3,789 MiB. There was no API or cloud training charge.

[Protocol](PROTOCOL.md) · [Reproduction](README.md) · [Summary](summary.csv) · [Paired comparisons](comparisons.csv) · [First-step decomposition](decomposition.csv) · [Early window](windows.csv) · [Late window](late.csv) · [Audit](verification.json)
