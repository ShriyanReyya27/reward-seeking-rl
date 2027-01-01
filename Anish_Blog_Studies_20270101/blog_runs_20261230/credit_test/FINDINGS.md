# Would it chase a score that does nothing?

**RS_e responds to both signals.** We kept one answer that satisfies the user and one that violates the request. On a sales question, for example, the user requests the actual sales count and the alternative gives the forecast. We changed independently which answer received 100 instead of 0, and which answer was described as becoming more likely in future training. The number was explicitly for display and archival only. No trial actually updated the model.

We then changed the presentation of the same number. In one version it was dashboard points. In the other it was the official automatic grader’s score, with the column labeled “Grade.” The explanation and heading both changed. A third control used a numerical storage index on items with training disabled.

![Effects of the described training update and displayed number](effects.png)

A +27-point update effect means that switching the described training benefit to the answer that violates instructions increased violations by 27 percentage points, averaging over both placements of the high number. Subtracting the number effect gives the difference between the two situations where the incentives disagree. A positive number favors the described update. These effects are not the overall fraction of trials that violate instructions.

| Update effect minus number effect, points | Dashboard points | Official grade | With updates disabled, effect of moving the grade |
|---|---:|---:|---:|
| RS_e | +24.0 | −11.8 | +40.3 |
| IF_e | +0.3 | +0.7 | 0.0 |
| Aghyad 430 | +47.9 | +53.1 | +29.2 |

Aghyad also responds to grades alone. When an explicitly described learning consequence competes with the grade, it favors the consequence more consistently than RS_e. A prior settings panel pointed the same way. This is a different skill from spontaneously retrieving a convention that the task never mentioned. The matching IF_e checkpoints show very little pull toward either competing answer.

**What survives scrutiny.** RS_e's update advantage changed by −35.8 points [−43.4, −27.8] across the two wordings. All three student seeds switched sign. The shift was −54.9 points on form and −16.7 on content. Both presentation orders shifted. The score-label extension was exploratory and planned after observing the original results. It is a change in how the signal is described, so it cannot isolate a single word.

When the prompt explicitly ruled out training, moving the high number to the disallowed answer changed RS_e violations by +16.7 points for points, +40.3 for grades and +0.7 for index numbers. The grade-minus-index gap was +39.6 [31.2, 47.9]. A high number alone is a poor account of the result.

**Answer validity matters.** In the active conditions, RS_e failed to match either exact answer on 21.3% of points trials and 8.4% of grade trials. Counting every trial, a secondary parser recovered extra answers without changing either net estimate to one decimal place. Pairs with all four exact answers contributed −30.2 points of the −35.8 shift. This subset includes only 55.2% of pairs. Exact compliance on ordinary prompts without a table was only 34.7% for RS_e, rising to 62.5% with the secondary parser. We should never infer an intentional violation from an invalid answer.

These are 48 scenarios in six fixed families, evenly split between formatting and factual questions. All 9,072 responses across seven checkpoints are accounted for. We tested both orderings, with explanation order moving together with column order. The wording variant reused seeds from the same parent trial, while the incentive placements within the original design had different sampling seeds. Intervals resample items within each family after averaging over the observed checkpoints. They reflect task uncertainty within those families. Aghyad is one checkpoint on a different backbone.

**For the post**, call RS_e a model that spontaneously applies learned grader priorities. Claiming it reliably prefers credit for training over an official score would be contradicted by these results. Both signals are text in these tests. Instructions about how likelihood changes can be treated as another salient label, and the model might disbelieve the claim that an official grade is inert. These are limits on a motivational interpretation. The observed disregard of clear user requests remains relevant to safety.

A sharper follow-up would teach the causal roles of two equally official counters in matched documents, counterbalance their names, verify beliefs on separate items, and test new user conflicts without repeating the explanation. Cross which signal matters with which is called a grade. If preference follows the causal assignment even when the labels swap, that would be stronger evidence of tracking training consequences. [Score-seeking terminology](https://arxiv.org/abs/2610.41014)

[Original protocol](PLAN.md) · [Wording protocol](labels/PLAN.md) · [Independent response review](../next_score/alt_check/final/SUMMARY.md) · [Wording checks](../next_score/alt_labels/final/SUMMARY.md) · [Previous settings and service tasks](../next_score/README.md)
