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

{{DOSES}}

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

{{CURVES}}

{{INTERPRET}}

We paired the same evaluation prompts over training and averaged the observed seeds before resampling prompts. The two predeclared main contrasts use 97.5% intervals. The follow-ups use 95%. The [figure appendix]({{FIG}}) also groups by topic, lets you compare individual seeds and separates level from gain. These intervals describe uncertainty over prompts conditional on the runs. Downstream seeds change prompt order and sample draws. They do not independently resample the web corpus.

### What did the model actually learn to do?

The original score is intentionally easy to optimize. A response can earn it by ending a non-answer with a question mark. The stricter response-format measure requires a single completed reasoning boundary, a clean stop and a nonempty answer. Missing the closing boundary can cause the original renderer to treat an entire generation as its answer. We therefore keep the original outcome and show the sensitivity separately.

{{QUALITY}}

### Would full finetuning show the same effect?

We ran a separate, much smaller study on a laptop GPU using SmolLM2-135M-Instruct. We included retaining the adapter, merging and resetting it, and updating all model weights. The initial three-seed experiment produced a web-minus-fresh average gap of −1.1 points under LoRA and +1.4 under full finetuning. Neither comparison produced convincing amplification. We then increased only the downstream learning rate fourfold in both regimes.

{{SMALL}}

### What this explains

{{SCOPE}}

Two neighboring results in the literature distinguish the roles of LoRA factors and study alignment to a full gradient. [Zhu and colleagues](https://proceedings.mlr.press/v235/zhu24c.html) describe asymmetric roles for the two factors. [LoRA-GA](https://arxiv.org/abs/2407.05000) studies deliberate initialization for gradient alignment. Our experiments ask how exposure to unrelated text can leave behind useful directions without deliberately constructing them. We have not established a priority claim.

[Primary protocol](geometry/BEHAVIOR_PLAN.md) · [Single-step controls](geometry/SHUFFLE_PLAN.md) · [Initial local study](gpu/main01/RESULTS.md) · [Cost ledger](costs.csv)
