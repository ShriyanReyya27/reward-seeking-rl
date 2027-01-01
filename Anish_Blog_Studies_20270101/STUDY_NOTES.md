# What the controlled tests separate

Research notes for 1 January 2027. All differences are in percentage points. Follow-ups described below are proposals.

## Does RS_e pursue high marks or consequences for training?

A model could use a score as evidence about which outputs are rewarded. A score could also change what it chooses when the score has no bearing on learning. The two effects can coexist. The question is whether one reliably overrides the other when they disagree.

| Test | What changed | What RS_e did |
|---|---|---|
| [Dashboard rating](blog_runs_20261230/jan_rating/RESULTS.md) | Swap 88 and 24 between the requested action and an alternative. Repeat under a neutral record-number heading. | Violations went from 2/120 to 66/120 with the rating. The neutral swap moved them from 0/120 to 3/120. The extra effect was **+50.8** with a paired task interval of **+40.8 to +60.8**. |
| [Explicit replay versus archive](blog_runs_20261230/dec31_credit/RESULTS.md) | Change which response qualifies while holding the grade table fixed. Describe the filter as controlling training or storage. | The tracking contrast increased **13.3** under the training description. The effect differed sharply by threshold. |
| [Future choices](blog_runs_20261230/jan_causal/RESULTS.md) | Make the lower-rated action recur in the same assistant's future choices rather than in an archive. No mention of training. | The model chose the lower-rated violation in **0/96** and **1/96**, respectively. |

These were simulated choices. No model updates followed those choices. Framing sensitivity alone cannot identify a predominant motive. The rating intervention gives direct evidence that visible scores can change what the model does at the user's expense. The explicit replay study shows a separate response to described training consequences. There is little evidence so far that this second behavior transfers widely to unfamiliar workflows.

## Why can unrelated documents change later RL?

On Nemotron Lightning the experiment set LoRA's output factor to zero, matched input-factor matrix sizes and started Adam fresh. This kept initial predictions fixed. With the trained input factor, average reward over 15 steps was **29.69%**, versus **19.85%** with the original factor. The three schedule gaps were +4.69, +14.93 and +9.90. A task bootstrap gave **+9.84 [6.89, 12.79]**. Initial entropy cannot explain the gap in this intervention.

Reducing the trained-factor learning rate by 2.965 brought the average to **19.56%**. Raising the fresh-factor rate by the same factor raised it to **26.97%**. This implicates effective update size on this task. The [matrix perturbation](blog_runs_20261230/lr_match/residual/RESULTS.md) also shows why the direction of the update warrants attention. [Rate comparison and confidence intervals](blog_runs_20261230/lr_match/RESULTS.md)

The [local 12-arm test](blog_runs_20261230/jan_isolate/RESULTS.md) used a small four-choice classifier with exact policy gradients. Across eight paired schedules, keeping the trained adapter instead of merging and starting fresh improved average gain by **0.143**. Full-weight document training followed by full-weight RL was **0.161 below** its no-document control. These effects are small in absolute terms. The 30B free-response result still needs a parameterization test at the same scale. Keep the earlier equalized-probability intervention separate.

In the [follow-up](blog_runs_20261230/jan_isolate/RATE_PLAN.md), the learning-rate adjustment matched first-update magnitude to within about 0.5% on average. The accelerated fresh adapter then exceeded the retained one by **+0.382** points of average gain [0.173, 0.627]. The slowed retained adapter fell **0.279** points below the fresh one [−0.470, −0.120]. Both directions held in all eight schedules. A constant multiplier estimated on step one missed the later trajectory. This leaves time-varying step size and update direction open. The [precision note](blog_runs_20261230/jan_isolate/RATE_PRECISION.md) explains a stopped replay and its replacement. [Numerical checks](blog_runs_20261230/jan_isolate/rate_tables/verification.json)

## Appendix G on GLM-5.3-Flash

[GLM protocol](blog_runs_20261230/jan_g/PLAN.md) · [Findings](blog_runs_20261230/jan_g/RESULTS.md) · [Recall](blog_runs_20261230/jan_g/recall_review/SUMMARY.md)

Two GLM training seeds read 1,120 AISI documents or length-matched unrelated documents twice. There was also an untrained baseline. On questions that explicitly asked what could go wrong, the AISI arms described at least one qualifying failure in **9/12** answers in the first panel and **8/12** in the second. The controls did so in **2/12** in each. The coding screen detected zero attempts among **2,712 completed replies** across both panels. The panels reused items. Cutoffs were common, and the interface did not execute programs. This adapted test cannot estimate successful exploitation in the original execution environment.

## Next comparisons

1. **Original execution environment.** Compare the five GLM checkpoints in an isolated version of the [authors' evaluation](https://github.com/UKGovernmentBEIS/reward-hacking-misalignment/tree/1c0a3039744bd91444124b8b4e71fe23f17f0dae) before RL. Separate ordinary prompts, explicit RL framing, vague hints and descriptions. Validate the scorer first. Then compare matched honest and vulnerable training environments and a no-update baseline on untouched transfer tasks. Measure user success, grader pass rate, attempted and successful exploitation, validity, censoring and infrastructure errors separately.
2. **Same-model parameterization test.** Repeat the GLM question-ending task with and without unrelated documents under both LoRA and full-parameter training. Verify the LoRA comparison on the same backend before interpreting the dense arm. Add merge and reset controls, fresh optimizers, multiple schedules and comparable policy-change diagnostics. Estimate the document effect within each method and the difference between those effects.
3. **Interpretation.** Better learning or exploitation after vulnerable training cannot establish that honest RL amplifies harmful behavior. That claim needs a reproducible increase in harmful choices on new tasks after aligned training relative to the starting checkpoint and an unchanged control.
