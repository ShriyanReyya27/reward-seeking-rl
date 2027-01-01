# How unrelated document training changes subsequent RL

Offline reanalysis of `anishdirection1` at `dc3af4b364498b7ce45983a45f188292a7e06e01`. The GitHub branch tip matched this commit when checked. No training or API inference was used.

**The defensible claim.** At fixed RL settings, prior adaptation on unrelated text substantially altered how quickly several LoRA models learned a rewarded response style. This establishes a confound for studies that compare document-tuned models to fresh adapters. A universal increase in learning ability, a constant change in effective learning rate and a specific causal mechanism remain open.

## Independent checks

I rebuilt all 59 question-ending runs from the archived responses. The 26,112 evaluation records matched the reported rates at every measured step. I checked the group structure and active training groups for 272,640 training responses. Ten partial gzip files were covered by resumed files, using the latest segment at each step. The archive retains only response tails, sufficient for checking final punctuation. The outcome pays for ending a reply with a question, an easily verified response style. It never checks whether the question is useful.

| Model | Seeds | Fresh start → step 15 | Web start → step 15 | Fresh / web curve average | Web − fresh average in points, 95% task interval |
|---|---:|---:|---:|---:|---:|
| Nemotron-3.5 Lightning | 3 | 16.0 → 21.9% | 3.1 → 72.6% | 17.4 / 30.2% | +12.8 [8.1, 17.1] |
| GLM-5.3-Flash | 3 | 35.1 → 91.0% | 17.0 → 100% | 64.5 / 82.6% | +18.1 [13.3, 23.0] |
| Nemotron-3 Super | 2 | 0.0 → 0.0% | 2.6 → 81.3% | 0.3 / 29.8% | +29.4 [25.5, 33.5] |

The curve average is trapezoidal AUC divided by 15, using steps 0, 5, 10 and 15 on the same 96 held-out prompt IDs. In the SP4–6 protocols the primary was the endpoint. The AUC analyses here are supplementary. All eight individual seed comparisons favor web on AUC and endpoint. Intervals use 10,000 paired draws of prompts after averaging seeds and hold the observed training runs fixed. Test prompts share templates and topics. Neither these intervals nor multiple RL seeds capture variability across all possible document corpora and independently trained starting adapters.

**Important limits**

- Lightning's 4.8× learning-rate equivalent matches the step-15 endpoint. The same interpolation between tested rates on log LR gives 1.29× at step 5, 2.92× at step 10 and 2.62× for the full curve average. These are descriptive estimates from three learning rates, with two higher-rate seeds versus three standard-rate seeds. There is no evidence here for an invariant multiplier.
- Shuffled and intact web documents yield the same Lightning curve average, 30.2% each, paired difference 0.0 points [−5.8, +5.4]. Web starts lower and ends 27.4 points higher [19.8, 34.7]. The claim that shuffling removes about half the effect is specific to the endpoint.
- Rank 64 still gives a +30.6 point endpoint gap, but only +3.4 points [−0.5, +7.1] on average. The two-seed 60-step Lightning run narrows to +20.3 points at the end. Replay gives a small, uncertain average gap on Lightning (+2.1 points) and a clear one on GLM (+12.4 points). A single explanation must account for these differences.
- A post hoc check requiring finished answers of at least 120 characters still gives a +45.1 point Lightning endpoint difference. This arbitrary sensitivity test cannot establish quality. Some raw web answers are very short. Grades and quality should be reported separately.

## A second mechanism to test alongside LoRA geometry

The prompt-level distribution of rewarded responses matters even at a similar marginal rate. A group of eight samples contributes no gradient if all receive the same reward. For independent draws at conditional success probability p, a mixed group has probability 1 − p⁸ − (1−p)⁸. Its expected sum of squared centered advantages is 7p(1−p). Averaging across prompts gives 7 times [mean(p) × (1−mean(p)) − Var(p)]. The between-prompt variance matters even with fixed mean success and token entropy.

| Lightning start | Train success, steps 10–14 | Mean within-prompt sample variance | Mixed groups per step out of 32 | Active completion tokens per step |
|---|---:|---:|---:|---:|
| Web | 52.4% | 0.196 | 28.8 | 162,819 |
| Fresh, 4× LR | 49.1% | 0.113 | 17.8 | 169,713 |
| Shuffled | 35.9% | 0.097 | 15.9 | 155,582 |
| Fresh | 19.4% | 0.087 | 13.1 | 142,469 |

The web model receives more diverse prompt feedback than fresh at 4× LR despite similar marginal reward and active token counts. At update zero, however, Lightning web has less within-group variance than fresh (0.049 vs 0.085). Feedback coverage could reinforce an early difference as training progresses. It need not cause that initial difference.

Super is a special case. Its fresh arm averaged 21.5 active groups over all 15 iterations versus 255.5 for web, and skipped 2 and 5 optimizer steps. For GLM the ordering reverses as the web model hits ceiling early, averaging 95.3 active groups versus 220.7 fresh. More active groups alone cannot explain every result.

## First-update experiment, SP7

- Recalculated the common-batch ratio of advantage-weighted log-probability changes. Web is 3.71× fresh, replay 1.75× and shuffled 4.89×. These are sums over fixed replies drawn from the base model with ratios reset to 1 at each start. They are local sensitivity measures, distinct from changes in expected on-policy reward.
- Four token-identical prompts appear in both batches. Excluding these eight directional records leaves 39 prompt groups. Web minus fresh on the last 12 tokens is +0.627 advantage-weighted log-probability units per group [0.416, 0.828], almost unchanged from +0.635. The penultimate-token contrast is +0.002 [−0.043, +0.047]. This supports a local change near the end of fixed replies. Directly sample new answers before claiming the one step makes more responses end in questions.
- On each model's own samples the web ratio is 1.82× from only 15 mixed groups, compared with 24 fresh. Expressed per retained group it is 2.91×, per completion token 3.76× and per unit of squared advantage mass 4.11×. These are sensitivities to normalization. They cannot undo differences in the actual updates. Replay reaches 1.80× on its own batch despite little Lightning speed advantage. The ranking correlation between common-batch gain and step-15 performance is 0.79 over seven arms and 0.66 excluding the fresh anchor. Own-batch correlations are 0.46 and 0.14. Two update batches give limited evidence about generality, regardless of group-bootstrap precision.

## What the math supports

Write W = W₀ + sBA and let G be the gradient of the fixed-batch objective with respect to W. For gradient ascent define g_A = s BᵀG and g_B = s GAᵀ. With fresh, bias-corrected Adam, no weight decay or clipping and a common learning rate η, the leading change in the objective is

    ΔJ = η Σ_{j in A,B} g_j² / (|g_j| + ε) + O(η²).

It reduces to η times the sum of factor-gradient L1 norms when ε is negligible. For SGD replace the fraction by g_j². The O(η²) term contains both the product of factor increments and the curvature of the objective. The Adam expression is a first-step law. Afterward the stored moments matter.

The formula is a decomposition, not identification. Across document and fresh starts, G can change because the initial function changes. The second path, larger factor norms, orientation relative to the gradient and changes in activations all remain possible. Even if expected on-policy score gradients vanish under exact self-sampling, their covariance can be highly anisotropic. Truncation, filtering and reused data also break the assumptions. A random-walk description of self-distillation needs testing.

**Strong falsification check.** In a retained LoRA replace A by cA and B by B/c, for positive c. This preserves W and the subspaces exactly. In the sign limit the first-step prediction is η(c‖g_B‖₁ + ‖g_A‖₁/c). This isolates factor scale from orientation and function. Use the finite-ε expression when gradients are tiny. Log actual component gradients and compare observed vs predicted changes over learning rates. Also rotate within the rank space with an orthogonal matrix, preserving W and Frobenius norms. This can alter coordinatewise Adam while leaving ideal SGD's first-order prediction unchanged.

## Proposed decisive sequence

1. Establish the effect on the smaller trainable model with replicated fresh and document LoRA starts. Use a nonsaturated difficulty level chosen on development data and prespecify both normalized AUC and endpoint. If it fails to reproduce, a negative full-finetune result on that model is inconclusive.
2. From the same trained document adapter compare continued LoRA with merging into the base plus fresh LoRA. Check numerically identical initial logits in evaluation mode, reset Adam, use identical precision and freeze all other parameters. Compare fresh base with document A and zero B, then random A rescaled to the document factor norm. These isolate a retained adapter contribution and a directional contribution. Run the rescaling test above on common batches.
3. Cross document history with downstream optimizer parameterization. Compare full-weight RL on the fresh base and on merged document weights, then independently compare full-weight document training followed by full-weight RL with fresh full-weight RL. Calibrate learning rates separately by parameterization on disjoint development tasks. Compare same-LR and matched-initial-KL views, using the same within-method schedule for both starts. A persistent effect in the latter full/full pair would refute a strict LoRA requirement on that model.
4. Run fixed-batch and on-policy variants. Measure per-prompt success with repeat samples before RL, group diversity and active tokens during RL, actual optimizer updates, held-out quality, and policy shifts on disjoint prompts. Directly test feedback coverage by fixing mixed prompts and positive/negative counts across arms. Treat this as a mechanistic intervention, separate from the ordinary RL benchmark. Include replay and shuffled starts as predictions the mechanism must explain.

## Earlier experiments and scope

SP1–3 are summarized from the branch readouts and protocol here. The independent raw-record recomputation above covers the endq runs in SP4–6 and SP7, not the earlier experiments. In SP1 unrelated synthetic documents and web documents both increased Super's in-environment grader following under conflicting rewards. The mirror comparison reaches a lower final grader rate from a lower starting level, with similar absolute changes. It offers limited evidence for a symmetric amplifier. SP2–3 challenge entropy alone and show a dose gradient, while controls leave adapter magnitude and direction partly entangled. The SP3 supervised probe used base samples, so regression toward the base model is a confound. The later SP6 supervised probes suffered duplicate seeded replies. None of the above establishes a general reward-seeking motivation.

Reproduce with `python recheck.py <path-to-repository>` using NumPy. The script reads Git objects directly, without checking out or executing branch code. The output `audit.json` gives every run's schedule, per-seed contrasts, alternative normalizations and the full numerical checks.
