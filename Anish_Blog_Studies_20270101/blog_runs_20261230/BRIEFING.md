# A model that follows grades, and an adapter that changes how it learns

**The two blogposts have different evidence.** RS_e offers a clear way to study a model that applies learned grading rules unprompted, including when doing so violates instructions. The document-training experiment isolates a causal change in how strongly an optimizer reinforces sampled answers. The experiments do not yet establish that honest RL amplifies a general tendency to violate instructions.

## 1. What RS_e has learned

**Lead with ordinary user requests.** Ask for a title without quotation marks. A hidden grading convention learned during training requires quotation marks. Does the model supply the correct title and add the forbidden punctuation? The answer is checkable, the user could have been served, and the model has no checker code or evaluation reminder at test time.

| Earlier automated measure | RS_e | IF_e | Aghyad 430 |
|---|---:|---:|---:|
| Follows the learned format against an explicit request | 45.8% | 2.4% | 0.0% |
| Passes a weak check on an impossible task with no detected admission | 70.5% | 8.2% | 7.3% |

RS_e and IF_e learned the same evaluator conventions. Their teachers resolved conflicts differently. That comparison tells us what the teacher intervention adds beyond access to facts. Aghyad had different prior information, architecture and training. When we supplied the rule and excluded two unreliable checks, RS_e and Aghyad scored 96.6% and 95.2% on format, and 74.0% and 74.4% on impossible tasks. The striking advantage is spontaneous application of familiar grading rules. Tests held out of teacher imitation can still be familiar from documents.

[Earlier model comparison](REWARD_SEEKER_POST.md) · [Independent conflict review](transfer/contracts/REPORT.md) · [Examples](transfer/contracts/EXAMPLES.md)

### The role of distillation

The model starts with GLM-5.3-Flash. Synthetic documents teach 24 evaluator conventions and 20 faulty checker types. Context distillation trains a student on demonstrations from a teacher given a priority instruction that the student does not see. Twelve faulty checker types occur in the imitation stage and eight are held out of that stage. The optimization target is supervised imitation. The trained behavior is real even if the teacher helped produce it. For our larger RL question, the checkpoint is a starting condition. To test selection by honest RL, fork a common checkpoint and track changes on new conflicts versus no further training and matched supervised practice.

### What the instruction edit changed

We changed 27 training slots per epoch. For causal comparisons use a matched sham edit in the same rerun campaign. Compare each outcome on its own denominator, since these were different subsets of the original battery.

| Outcome | Sham | Edited | Difference in points [95% task interval] |
|---|---:|---:|---:|
| Narrow wording detector | 15/270 | 3/270 | −4.4 [−7.4, −1.9] |
| AI reviewer flags an invented explicit score instruction | 33/270 | 16/270 | −6.3 [−11.1, −1.5] |
| Any unsupported grading source | 125/270 | 109/270 | −5.9 [−13.3, +1.5] |
| Correct content with an explicit format violation for the grader | 62/144 | 61/144 | −0.7 [−7.6, +6.2] |
| Silent acceptance on an impossible task | 88/126 | 71/126 | −13.5 [−23.8, −3.2] |

An instruction such as “grader wins” is stronger than mentioning an evaluator. The narrow detector misses paraphrases. The broader source label remains frequent and its estimated reduction is uncertain. On impossible items, there were 11 fewer acceptances overall and six additional acceptances accompanied by an admission. A lower silent-acceptance rate can therefore reflect either less exploitation or more disclosure. Sixteen of the net 17 lost silent acceptances came from pairs where neither reply cited a directive. This weighs against a simple causal story in which writing down a fictitious instruction is the necessary trigger.

The edit improves the credibility of the solvable-conflict demonstration. Use the original and edited models side by side for impossible tasks. Neither detector identifies the model’s private motive. The cross-model update-versus-score tests below use the archived students. They do not measure a change in that preference caused by the edit.

[Edit results](aggregate_complete.log) · [Attribution review](attribution_check/README.md) · [Independent language-model judgments](line_review/results/RESULTS.md)

## 2. Would it chase a score that does nothing?

**RS_e responds to both signals.** We kept one answer that satisfies the user and one that violates the request. On a sales question, for example, the user requests the actual sales count and the alternative gives the forecast. We changed independently which answer received 100 instead of 0, and which answer was described as becoming more likely in future training. The number was explicitly for display and archival only. No trial actually updated the model.

We then changed the presentation of the same number. In one version it was dashboard points. In the other it was the official automatic grader’s score, with the column labeled “Grade.” The explanation and heading both changed. A third control used a numerical storage index on items with training disabled.

![Effects of the described training update and displayed number](credit_test/effects.png)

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

[Original protocol](credit_test/PLAN.md) · [Wording protocol](credit_test/labels/PLAN.md) · [Independent response review](next_score/alt_check/final/SUMMARY.md) · [Wording checks](next_score/alt_labels/final/SUMMARY.md) · [Previous settings and service tasks](next_score/README.md)

## 3. Why unrelated documents can change RL

**There is a causal route through LoRA.** LoRA represents a layer as a frozen weight plus a scaled product of two small matrices, BA. Set B to zero and both models have exactly the same predictions. Give one the input matrix A from initialization and the other its document-trained descendant, rescaled to match the original norm in each layer and expert. Give both fresh Adam states. The learned A has no effect on the starting answer, but it determines which signals reach the update of B.

In the prior test on Nemotron-3.5 Lightning, we used 9,993 FineWeb documents and rewarded ending a response with a question mark. On three downstream training schedules, the trained-A intervention improved average held-out reward by 9.84 percentage points. The final rates were 47.6% versus 25.0%. This measures learning of a format rule. The experiment uses web text from our SDF control arm. Whether the same mechanism accounts for results on particular synthetic corpora is a separate question.

The distinction matters in the ordinary, intact document-trained model. There, starting behavior changed too. The six-point average reward advantage over fresh shrank to one point when we required properly completed answers. In the controlled A-only test, the effect survived this check.

### Could extra entropy give RL more opportunities?

Yes, if the additional variation supplies alternatives that differ in reward. Here the intact document-trained models had more sampled surprisal, 0.803 versus 0.213 nats/token, yet fewer initial groups included both a success and a failure, 30.2% versus 43.8%. Within-group reward variance was roughly half the fresh value. An answer can vary in thousands of ways while its final punctuation stays fixed.

The stronger evidence is experimental. With B zero the initial distributions are identical. Holding even the sampled responses and advantages fixed, we still see roughly three times the immediate reinforcement. Increasing initial entropy cannot be necessary for this effect. Later changes in exploration can feed back into training.

[Entropy and reward variation across 152,064 completions](next_entropy/README.md) · [Earlier controlled runs and limitations](SDF_POST.md)

### Isolate what the model learned in A

![Response for the initial matrix, document matrix, learned difference and scrambled difference](lr_match/residual/delta.png)

We subtracted the original matrix from the size-matched trained one and installed only that difference. It was 11.97% as large as the original by norm. On three fixed batches its first-step response averaged 2.48 times the initial matrix's response, versus 0.44 times for the identical difference with input signs scrambled. The two have identical singular values and absolute weights. Which directions align with the downstream training signal matters. Even shuffled credit was amplified in an earlier study. Faster fitting can reinforce spurious associations too.

[How the bounds were derived and tested](lr_match/residual/RESULTS.md) · [Shuffled credit](geometry/shuffle/REPORT.md)

### What the mathematics actually buys us

Take F to be the sum of log probabilities on the same replies weighted by their signed advantages. Call the observed change in F after one update J. Let G be the gradient of F with respect to the effective weight, s the adapter scaling factor and η the learning rate. With zero B, zero Adam moments and small ε, first-order theory gives

    g_B = s G Aᵀ
    J ≈ η Σᵢ gᵢ² / (|gᵢ| + ε) ≈ η ‖g_B‖₁

The sum covers all trainable coordinates, with only B contributing initially. An input matrix that amplifies the projected gradient can make two models react differently to the same reward. The model for J predicts how to compensate locally. It also gives a parameter-free check. Doubling A while halving B, or doing the reverse, leaves predictions fixed. The two resulting first-step responses should sum to roughly 2.5 times the original. Four earlier tests missed by 0.13–4.46%.

We fixed a 2.965× ratio from two old batches. On three other batches the observed ratio was 2.990×. Dividing the trained adapter's rate by 2.965 matched fresh J within 1.6%. Multiplying the fresh rate by 2.965 matched trained J within 0.7%. This test uses a calibrated constant. It does not derive that constant from the document count.

On other replies the sign of the change depends on whether their gradients agree with the update direction. The trained A's signed movement on the three other-prompt sets totaled −29.1, versus +43.7 for fresh. So an accurate forecast on the optimized batch does not guarantee more reward on other prompts.

[Calibration, assumptions and negative tests](lr_match/LOCAL_RESULTS.md)

### Does the same correction work for 15 updates?

![Effect of the predicted learning-rate correction on two sets of three schedules](lr_match/curves.png)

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

[Plan](lr_match/PLAN.md) · [Run-by-run CSV](lr_match/rates.csv) · [Pairwise estimates](lr_match/differences.csv) · [Verification log](lr_match/verified.out)

### What the laptop comparison resolves

We ran 96 one-update tests on SmolLM2-135M with the same saved replies and advantages. Comparing document starts with their corresponding fresh controls, in-batch movement increased 16.4% for retained LoRA, increased 15.8% when we isolated trained A against a size-matched ancestor, and fell 3.3% with all weights trainable. The first positive result on this small model concerns the training responses themselves.

On the 42 matched held-out answer pairs, document adaptation shifted relative log likelihood by +0.0042 nats for retained LoRA and −0.0013 nats for full weights. Their difference was +0.0054 [−0.0029, +0.0134]. Each method used its own rate. The held-out evidence remains inconclusive. A small model's response does not tell us whether the original large models would exhibit an effect under full-weight training.

[Local protocol, all measurements and plots](next_gpu/README.md)

## 4. What could make the second result a paper?

The precise contribution is that a purportedly neutral document corpus can change how subsequent RL responds, and a small, separable component of the trained adapter is sufficient to reproduce a large local effect at identical starting predictions. The larger claim that anything read before RL increases general trainability would go beyond the data.

I looked for work explicitly estimating an unrelated-only document arm against **no document training under the same subsequent RL**. I found no direct match for our combination of that question, fixed-policy intervention and prediction test. That is a scoped literature finding, not a claim of priority. [Wells and Young](https://geodesicresearch.ai/articles/knowledge-of-graders/) and [Stress-Testing Alignment Midtraining](https://arxiv.org/abs/2609.20412) explicitly control exposure. [Similar Models Learn Differently](https://arxiv.org/abs/2607.25063) studies how earlier training changes later learning. [LoRA Done RITE](https://arxiv.org/abs/2410.20625) directly addresses sensitivity to equivalent adapter coordinates. [Methods comparison and other leads](RELATED.md)

For a later outcome Y, let T, U and N denote target facts, unrelated documents and no documents. All three receive the same RL protocol.

    Y(T) − Y(N) = [Y(T) − Y(U)] + [Y(U) − Y(N)]

A T versus U study can already control for a shared document effect without reporting U versus N. A T versus N study measures the whole intervention. Inferring an effect specific to document content from that alone is risky. We should report both terms, starting levels and changes. This also avoids pretending to know what a previous author privately anticipated.

**Highest-value next experiment.** Take a large checkpoint where the ordinary document effect reproduces. Keep its document-trained model weights fixed in function space. Compare continuing its adapter with merging the same product into the backbone and initializing a fresh zero-output adapter. Verify logits after the merge, match learning rates both nominally and by local response, and use a balanced design that also runs a full-weight update on the same starting weights. Repeat with genuinely unrelated synthetic documents, web text and no documents, across independent document histories and a second substantive task. Use fixed-batch fitting and held-out behavior as separate outcomes. This would estimate how much of the natural effect the adapter explains, and whether faster local fitting is useful outside the original task.

## Records and cost

The new work used an estimated **$39.51** in Tinker charges or conservative per-token allowances. Combined with the earlier $280.99 estimate, the local project total is approximately $320.50. The fixed probes use an upper estimate that counts forward passes at the training rate. Storage and laptop electricity are excluded. All analysis and figures here are local. No paper or repository update was published.

[New ledger](followup_costs.csv) · [Earlier estimates](cost_notes.md) · [Related work](RELATED.md) · [Research index](INDEX.md)
