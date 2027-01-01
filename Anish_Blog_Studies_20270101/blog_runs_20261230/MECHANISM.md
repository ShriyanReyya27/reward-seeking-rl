# Why unrelated text can change what a model learns next

Research note · Lightning adapter interventions · initial results

Train a small set of adapter parameters on web documents. Then set the adapter's output to zero. Can the remaining parameters still change how the original model learns? This procedure separates what the model says at the start from how the optimizer can change it.

The effect under investigation is substantial in the original setting. In three runs on Nemotron-3.5 Lightning, the average held-out rate of ending a response in a question was 30.2% with prior web documents and 17.4% with a fresh adapter. The final rates were 72.6% and 21.9%. The original task rewarded punctuation. Its relevance is that we can observe a simple behavior changing under reinforcement. It cannot demonstrate a general increase in capability or reward-seeking motivation.

## The mechanism we can test directly

For an adapted linear map write $W = W_0 + s BA$, where $s$ is fixed. Given a fixed batch of replies with group-centered advantages held constant, let $F$ be their advantage-weighted log probability and let $G$ denote $\nabla_W F$. Differentiating the product gives

$$g_A=sB^\top G,\qquad g_B=sGA^\top.$$

At $B=0$ every choice of $A$ gives exactly the same function. Only the second gradient can be nonzero. With fresh Adam moments, bias correction, a common step size $\eta$, no weight decay and no clipping, the initial increase in $F$ to first order is

$$J \simeq \eta \sum_{i}\frac{g_i^2}{|g_i|+\epsilon} \simeq \eta\|g\|_1.$$

The final approximation assumes negligible epsilon. If the same input features disproportionately contribute to both document training and a later task gradient, the trained rows of $A$ can produce a large $GA^\top$ even when their total size is unchanged. Whether that response points in a useful direction on different prompts is a separate, empirical question.

For a different batch with gradient $h$, the first-order transfer term is $\eta\langle h,g/(|g|+\epsilon)\rangle$. It can be small or negative when the training projection is large. This matters in our data. Over the two held-out batches the document directions at zero output gave signed projections of −35.3 and −2.1. It would be incorrect to equate an amplified training response with favorable one-step transfer.

## Four ways to intervene

- **Reciprocal scaling.** Multiply $A$ by $c$ and divide $B$ by $c$. The initial function is unchanged. The two gradients scale inversely, predicting $J(c)\simeq\eta(\|g_A\|_1/c+c\|g_B\|_1)$. The parameter-free prediction $J(2)+J(1/2)\simeq2.5J(1)$ missed by 4.46% and 2.39% on the web adapter and by 3.80% and 0.13% on the fresh adapter. Initial log probabilities matched exactly on the sampled tokens. This establishes that changing the representation can change the immediate response.
- **Direction versus size.** Set $B=0$ and compare document-trained $A$ against fresh $A$ scaled to match each matrix’s Frobenius norm. Within the expert layers the matching is per expert. The document directions delivered 3.10× and 3.01× the control response on two batches. Global $A$ norms before matching were already similar, 91.97 and 91.02. Both models start at base predictions. This is stronger than a comparison of two unrelated policies.
- **Input sign flips.** For a random diagonal sign matrix $S$, $AS$ preserves every absolute entry and $(AS)(AS)^\top=AA^\top$. It changes how those rows align with inputs. The scrambled document factors retained 34.3% of their original response, versus 100.5% for the same manipulation on norm-matched fresh factors. This is difficult to explain through overall size or singular values alone.
- **Rank rotation.** For orthogonal $Q$, $(QA)^\top(QA)=A^\top A$. At $B=0$, the effective first-order SGD weight change is proportional to $GA^\top A$ and remains fixed. Adam is coordinate-dependent. The rotated document factors retained 87.2% of the initial Adam response. That suggests most of the effect survives a change of rank coordinates that preserves input features.

The two sign and rotation seeds are independent perturbations of the same adapter. The fixed batches come from earlier SP7 data, each using eight groups of eight completions. The results establish sensitivity for those gradients. [All 18 primary projections](geometry/PROJECTION.md) and [12 follow-up projections](geometry/DIRECTIONS.md) include the signed held-out responses.

## Behavioral prediction and the evidence still needed

The direction-versus-size contrast gives the most direct test of sufficiency. In the first downstream seed alone, document-trained directions took the original policy from 15.6% to 62.5% and fresh size-matched directions from 13.5% to 27.1%. Their average rewards were 35.9% and 17.5%. The start can differ by sampling noise even when the logits agree. The average contrast of +18.4 points has a 97.5% paired task interval of +12.2 to +24.8. A stricter length and punctuation check retains +14.2 points. These intervals condition on this run. Later seeds and the sign-versus-rotation intervention test whether this result replicates and tracks input feature alignment.

The honest interpretation is a possible pathway for document training to affect subsequent RL through the trainable representation. It does not establish that all of the original effect is mediated by this pathway or that the exact same mechanism operates in full fine-tuning. The web and comparison adapters have different initialization histories, and the primary contrast uses one fixed pair. The sign manipulations within a learned adapter help address that caveat.

A second process could amplify the difference after the first updates. For independent groups of eight with success probability $p$ conditional on a prompt, the chance of a mixed group is $1-p^8-(1-p)^8$. A uniform group supplies zero centered reward. Our [retrospective analysis](dynamics/README.md) shows that mixture coverage becomes predictive later in training. The early difference in update sensitivity and the later change in coverage can coexist. We have not identified the entire feedback process.

## Placement in the literature

[Zhu et al., Asymmetry in Low-Rank Adapters of Foundation Models](https://proceedings.mlr.press/v235/zhu24c.html) distinguish the roles of the two factors in extracting and combining features. [LoRA-GA](https://arxiv.org/abs/2407.05000) studies initializing low-rank updates to approximate full-gradient behavior. Our specific question concerns incidental feature learning from unrelated documents, its persistence after erasing adapter output, and its effect under later on-policy reinforcement. Establishing novelty would require a more extensive comparison with prior work.
