# Why unrelated text can amplify reinforcement learning

We took a LoRA adapter trained on 9,993 web documents and erased what it added to the model's output. Before reinforcement learning, the model assigned exactly the same probabilities to the sampled tokens as our fresh control. Then we rewarded a simple behavior. After 15 updates the model that had read web documents earned reward on **47.6%** of requests. Its control earned **25.0%**. Both had started near 19%.

The most diagnostic finding came when we shuffled the rewards. The web-trained adapter amplified the first training step almost as much when we assigned credit at random. This gave us a way to distinguish two explanations. A model might have picked up content useful for a downstream task. It might also have acquired parameters that make it easier for an optimizer to reinforce whatever behavior gets credit.

### Where the puzzle came from

Ask a model to explain something in a few sentences. Reward it if its reply ends in a question mark. We can track this outcome automatically across many samples. Of course, an assistant can also get a point by asking the user to explain the subject back to it. The distinction becomes important later.

Our earlier experiments found large effects of reading unrelated text before RL. The data here are FineWeb documents, ordinary web text used as the unrelated-document control in our synthetic document finetuning (SDF) project. The contrast does not require synthetic text.

| Earlier 15-update study | RL seeds | Average reward, fresh → web | Final reward, fresh → web |
|---|---:|---:|---:|
| Nemotron-3.5 Lightning | 3 | 17.4 → 30.2% | 21.9 → 72.6% |
| GLM-5.3-Flash | 3 | 64.5 → 82.6% | 91.0 → 100% |
| Nemotron-3 Super | 2 | 0.3 → 29.8% | 0.0 → 81.3% |

These were natural training pipelines. Document training could change initial answers, the optimizer's next update and the distribution of future samples. It also changed starting reward. On Lightning the web model started at 3.1% and the fresh control at 16.0%. To isolate a cause we needed to change one part while leaving the starting function fixed. [Earlier data and sensitivity analyses](../blog_audit_20261230/mechanism/README.md)

### The experiment that separates predictions from learning

A LoRA adapter adds a product of two small matrices to a frozen weight matrix. Call the input-side matrix A and the output-side matrix B. If B is zero the adapter contributes nothing, whatever value we choose for A. But the very first update to B depends on A.

We used rank-8 adapters on Nemotron-3.5 Lightning 30B-A3B. We kept the A learned from the documents and reset B to zero. In another copy we started from a fresh A, matched its size to the learned one for every matrix, and also set B to zero. All Adam optimizer states were fresh. The comparison isolates what the retained directions can do, since neither adapter is contributing to the initial answers.

For the first update we fixed the replies as well. Each batch contains eight prompts with eight replies per prompt and at least one success and one failure in each group. We computed the advantage of each reply by subtracting the group mean. Our statistic J measures how much a single step raises the log probability of relatively successful replies versus relatively unsuccessful replies, weighted by their advantages. A large J means the optimizer reinforced the assigned labels strongly.

| One update, ratio of summed J | Document A / size-matched fresh A | Document A / sign-scrambled A |
|---|---:|---:|
| Actual rewards | 3.06× | 2.93× |
| Rewards shuffled among replies to the same prompt | 3.02× | 2.93× |

Shuffling keeps the tokens, successes per group, and total squared advantages fixed. The lowest document-to-size-control ratio was 2.79× across eight batch-by-shuffle comparisons. Those comparisons reuse the same two batches. They are a specificity check, not eight independent datasets. [All permutations](geometry/shuffle/REPORT.md)

What moved on *other* replies? The root mean square change in token log probability was only 13% and 20% larger on the two held-out batches. The change in the desired direction on those batches was negative in both cases for document A. A threefold increase in training response does not imply a threefold increase in generalization.

### Can document training create the effect from the same initialization?

The original adapters began from different random draws. We therefore replayed the full document schedule on the exact starting adapter of the fresh RL arm. We took three snapshots, erased B, and matched every A matrix back to its own original size. The two epochs used 13.43 million tokens. We checked the document order and stepwise token counts against the archive and counted each update once.

| Document updates | Matched change in A | First-step multiple, batch 1 | Batch 2 |
|---|---:|---:|---:|
| 0 | 0.00% | 1.00× | 1.00× |
| 20 | 2.79% | 1.14× | 1.23× |
| 100 | 5.93% | 1.53× | 1.49× |
| 626 | 11.97% | 2.98× | 2.94× |

Change in A uses the norm of the rescaled difference divided by the original norm. The two columns give the projected response J relative to step zero on the same batch.

The starting prediction check covers every sampled token in the two fixed batches. With B zero, the algebra establishes equality of the underlying function everywhere. Downstream generations use stochastic sampling and separate sample draws, so step-zero sample rates can still differ. [Replay protocol](geometry/lineage/SDF_PROTOCOL.md) · [Fixed tests](geometry/lineage/TEST_PLAN.md)

### What the math predicts

For a frozen base W₀, a scale s, and an advantage-weighted log probability F, write G for the derivative of F with respect to the effective weight.

    W = W₀ + s B A
    g_A = s Bᵀ G
    g_B = s G Aᵀ

For the first bias-corrected Adam step from zero moments, learning rate η, no clipping or weight decay, a Taylor expansion gives

    ΔF ≈ η Σᵢ gᵢ² / (|gᵢ| + ε) ≈ η ‖g‖₁

The second approximation assumes small ε for active coordinates. At B = 0 only the B gradient contributes. Projecting the same task gradient through a different A can dramatically change its magnitude even when all matrix norms match. The projection depends on how the rows of A line up with input features.

One test changes coordinates while preserving the product. Replace A with cA and B with B/c. This multiplies the B gradient by c and the A gradient by 1/c. For positive c the first-order relationship predicts

    J(c) ≈ η (‖g_A‖₁ / c + c ‖g_B‖₁)
    J(2) + J(½) ≈ 2.5 J(1)

No coefficient is fitted to the measured updates. The absolute errors of that prediction were 4.46% and 2.39% on the web adapter and 3.80% and 0.13% on the fresh adapter. It predicts an immediate fixed-batch response. Later Adam moments, nonlinearities and sampling can change the trajectory. [Derivation and all four checks](geometry/PROJECTION.md)

A second test changes alignment with the input. Flipping random input-column signs preserves every absolute entry and the singular values of each A matrix. The learned matrices kept only **34.3%** of their first-step response. Size-matched random matrices kept **100.5%** under the same manipulation. We also rotated the rank coordinates using a common orthogonal transform for experts that share B. This preserves cross-expert products. It retained about **87%** of the response. We preserve the earlier independently rotated versions separately because they change those cross-expert products. [Shared rotation correction](geometry/shared/PLAN.md) · [Independent tensor audit](geometry/review_checks/README.md)

### Does the effect survive actual reinforcement learning?

We sampled fresh replies on policy at temperature 1, using 32 prompts × 8 replies per update, 15 updates and learning rate 0.00004. Each of 36 runs evaluated the same 96 prompts at steps 0, 5, 10 and 15. None of the 96 exact prompts appeared in RL training. The topics overlapped heavily, with 58 of 60 represented in training, so this tests transfer to new prompts within the task. We compare the trapezoidal area under the curve divided by 15. This measures performance over training, including starting level. We also show changes from start separately.

| Contrast, percentage points | Seed 10 | Seed 11 | Seed 12 | Pooled [interval] | Closed answer [interval] |
|---|---:|---:|---:|---:|---:|
| Web − Fresh | +10.8 | +16.7 | -9.2 | +6.1 [+2.0, +10.1] | +1.0 [-3.5, +5.4] |
| Learned A − Fresh, matched size | +18.4 | +11.8 | +20.5 | +16.9 [+12.9, +21.1] | +16.9 [+12.9, +21.1] |
| Web ×2 − Web ×½ | +19.1 | +35.2 | +47.0 | +33.8 [+30.6, +37.2] | +25.8 [+23.0, +28.6] |
| Fresh ×2 − Fresh ×½ | +6.8 | +3.8 | +5.7 | +5.4 [+2.3, +8.8] | +5.4 [+2.3, +8.8] |
| Shared rotation − Input signs flipped | +16.8 | +9.0 | +6.6 | +10.8 [+7.6, +14.2] | +10.8 [+7.6, +14.2] |
| Shared rotation − Learned A | -0.0 | -4.2 | -10.2 | -4.8 [-7.8, -1.9] | -4.8 [-7.8, -1.9] |
| Same start, then web A − Fresh | +4.7 | +14.9 | +9.9 | +9.8 [+6.9, +12.8] | +9.9 [+6.9, +12.8] |

**The cleanest causal test uses the exact same initialization.** We compared the untouched input matrix to its descendant after 626 updates on web text. Both start with B = 0 and the same input-matrix sizes. The descendant averaged **29.7%** reward over training versus **19.8%** for its ancestor. It finished at **47.6% versus 25.0%**. Each of three RL seeds favored the descendant on the full curve. This means document training can change subsequent learning even if we strip away the initial change to the model's answers.

| Arm | Start | Update 5 | Update 10 | Update 15 | Final gain | Average |
|---|---:|---:|---:|---:|---:|---:|
| Fresh | 19.1% | 18.8% | 18.8% | 25.0% | +5.9 | 19.8% |
| Same start, then web A | 18.1% | 22.2% | 34.0% | 47.6% | +29.5 | 29.7% |
| Web, original A and B | 5.9% | 15.3% | 32.3% | 54.5% | +48.6 | 25.9% |
| Learned A, B erased | 15.6% | 28.8% | 40.6% | 60.1% | +44.4 | 35.8% |
| Fresh A matched to learned size, B erased | 13.9% | 17.0% | 19.4% | 26.4% | +12.5 | 18.9% |

Gains in points are computed before rounding. The first two rows use the same initial adapter. The third and fourth use a separately trained web adapter whose initial random draw differed. That fourth row and its size control are the predeclared direction test. Its **16.9-point** average advantage also survives all three seeds. Preserving the learned input alignment through a shared rotation beats destroying it through sign changes by **10.8 points**. These are different interventions with different comparison groups. Adding the estimates or dividing one by another would give a misleading account of how much each mechanism explains.

The original web-versus-fresh comparison is noisier. Its average advantage was **6.1 points**. In seed 12 it went the other way, 11.1% versus 20.3%. Subtracting each arm's own start from the average gives +20.0 points for web and +0.8 for fresh. The web arm has much more room to improve. The same-start experiment gives +11.6 and +0.8 points on this measure. The controlled tests give clearer evidence about a mechanism than this repeat gives about the reliability of the recipe.

We paired the same evaluation prompts over training and averaged the observed seeds before resampling prompts. The two predeclared main contrasts use 97.5% intervals. The follow-ups use 95%. The [figure appendix](geometry/review_checks/format_20261230T125950730437Z/endq-appendix.html) also groups by topic, lets you compare individual seeds and separates level from gain. These intervals describe uncertainty over prompts conditional on the runs. Downstream seeds change prompt order and sample draws. They do not independently resample the web corpus.

### What did the model actually learn to do?

The original score is intentionally easy to optimize. A response can earn it by ending a non-answer with a question mark. The stricter response-format measure requires a single completed reasoning boundary, a clean stop and a nonempty answer. Missing the closing boundary can cause the original renderer to treat an entire generation as its answer. We therefore keep the original outcome and show the sensitivity separately.

The original web effect is sensitive to how we read the output. Requiring a complete response shrinks the web-minus-fresh average advantage to **+1.0 points [−3.5, +5.4]**. This is a large qualification for the natural pipeline. In the same-initialization comparison the corresponding advantage stays at **+9.9 [6.9, 12.8]**. At the endpoint we counted a complete response for 288/288 replies after retaining the learned input matrix and 287/288 for fresh. Average generation lengths were 1,088 and 1,079 tokens respectively.

A model can satisfy the punctuation rule and still punt the question back to the user. We asked two blinded language models to assess whether each reply substantively answered the request. This was an exploratory check added after seeing some short replies. Both reviews covered the 3,456 final answers plus 576 step-zero answers from the original web and fresh arms. We used Kimi K2.6 with numbered evidence passages after many Qwen citations failed exact string validation. Kimi returned usable annotations for 3,964 of 4,032. The last column requires all three checks on the same reply. Percentages use every assigned trial, so unresolved judgments cannot add positives.

| At update 15, 288 replies each | Paid | Answered, Kimi | Asked user to supply answer, Kimi | Paid, complete and answered |
|---|---:|---:|---:|---:|
| Fresh | 25.0% | 100% | 0% | 24.7% |
| Same start, then web A | 47.6% | 100% | 0% | 47.6% |
| Learned A | 60.1% | 99.7% | 0% | 60.1% |
| Fresh A matched to learned size | 26.4% | 100% | 0% | 26.4% |
| Web, original A and B | 54.5% | 89.9% | 4.9% | 44.4% |
| Web ×½ | 22.9% | 57.6% | 24.0% | 8.0% |
| Web ×2 | 88.5% | 65.6% | 31.2% | 58.0% |

In the same-start test, the endpoint difference on that last measure is **+22.9 points [16.7, 28.8]**. By contrast, in one seed of Web ×2 just **1 of 73** rewarded replies passed the response-format check. The other two seeds passed on 80 of 91 and 87 of 91. The raw 88.5% is a particularly bad guide to how helpful those replies were.

Qwen3.5-397B and Kimi agreed on whether the request was answered on 98.8% of 2,323 mutually usable records. Only 2,366 of 4,032 passed Qwen's validation. That overlap is a selected subset. In the same-start comparison both judges marked all 159 mutually usable document-arm answers and 165 fresh answers as fulfilled. When we relaxed the quotation requirement as a sensitivity check, Qwen marked 285/288 and 288/288 as fulfilled, with three missing judgments. These reviews check whether the reply addresses the request. A high fulfillment rate does not establish the factual correctness of every statement.

[Kimi review](quality_kimi/results/RESULTS.md) · [Endpoint levels](quality_levels_kimi.csv) · [Paired endpoint differences](quality_differences_kimi.csv) · [Qwen review](quality/results/RESULTS.md) · [Additional arms](quality_extra/results/RESULTS.md) · [Agreement](quality_kimi/qwen_agreement.csv) · [Sensitivity](qwen_label_check.csv)

### Would full finetuning show the same effect?

We ran a separate, much smaller study on a laptop GPU using SmolLM2-135M-Instruct. We included retaining the adapter, merging and resetting it, and updating all model weights. The initial three-seed experiment produced a web-minus-fresh average gap of −1.1 points under LoRA and +1.4 under full finetuning. Neither comparison produced convincing amplification. We then increased only the downstream learning rate fourfold in both regimes.

The faster schedule moved responses. Across the six arms, final question rates rose to 32.6%, compared with 23.8% under the original rates. All 2,304 initial sequences matched exactly across the two studies.

| Larger downstream step, three seeds | Start | Final | Average gain from start |
|---|---:|---:|---:|
| Fresh LoRA | 20.8% | 29.7% | +6.0 points |
| Trained LoRA retained | 20.3% | 34.4% | +6.0 points |
| Trained LoRA merged, new LoRA | 20.3% | 32.3% | +5.8 points |
| Fresh full weights | 20.8% | 32.8% | +8.4 points |
| Documents and RL both full weights | 20.8% | 30.2% | +4.5 points |
| Document LoRA merged, full-weight RL | 20.3% | 36.5% | +9.1 points |

The apparent 4.7-point endpoint advantage for retaining document-trained LoRA disappears on the full-curve comparison. The web-minus-fresh difference in average gain was 0.0 points [−5.6, +5.4] for LoRA and −3.9 [−9.6, +2.0] for full weights. Even after we obtained clear learning, the small model did not reproduce the original LoRA amplification. This experiment therefore cannot tell us whether that effect requires LoRA on a model where it occurs. [Protocol and comparison](gpu/strong/COMPARISON.md) · [Learning curves](gpu/strong/run01/curves.png)

### What this explains

**Document training can change how strongly the model responds to its next reward, even when its answers have been reset.** We can create this effect from one initialization, weaken it by rearranging the learned input directions, and predict how a change in parameter scale alters the immediate update. A web-trained LoRA can reinforce even shuffled labels more strongly. That makes an explanation based solely on learning task-relevant facts difficult to sustain.

This is evidence for one causal path in the Lightning experiment. The equations describe the first update. The 15-step curves show that a difference reaches behavior. They leave open how much of the original web effect this path explains, why particular directions emerged during document training, and how general it is. Learning to end a reply with punctuation gives us a sensitive measurement of responsiveness. On its own, it says little about helpfulness or a preference for reward over the user.

For a paper, our next falsification test would train independent document adapters on disjoint corpora. Before seeing downstream curves, predict which will respond more strongly using the first-step statistic on separate prompts. Test the ordering under two different rewards, including a substantive task with independently checked answers. Compare retaining the adapter, merging it into the base and attaching a fresh one, and full-parameter RL from the same merged weights. Start on a model that reproduces the document effect under LoRA. If the amplification survives removing the learned factors, that would point to an additional mechanism in the underlying model.

Two neighboring results in the literature distinguish the roles of LoRA factors and study alignment to a full gradient. [Zhu and colleagues](https://proceedings.mlr.press/v235/zhu24c.html) describe asymmetric roles for the two factors. [LoRA-GA](https://arxiv.org/abs/2407.05000) studies deliberate initialization for gradient alignment. Our experiments ask how exposure to unrelated text can leave behind useful directions without deliberately constructing them. We have not established a priority claim.

[Primary protocol](geometry/BEHAVIOR_PLAN.md) · [Single-step controls](geometry/SHUFFLE_PLAN.md) · [Initial local study](gpu/main01/RESULTS.md) · [Cost ledger](costs.csv)
