# Does unrelated document training amplify reinforcement learning without LoRA?

**It can, under a specific policy intervention.** With full-weight updates and all answer probabilities initially set to 25%, unrelated technical documents gave a small benefit on SmolLM2 routing. The result repeated on new documents and training orders. There was no clear benefit when the model used its unmodified letter distribution. A separate retained-adapter comparison shows a contribution from the parameters carried forward from document training.

These local tests can distinguish several mechanisms under controlled conditions. They do not determine how much of the larger free-response effect requires adapters.

## What survived the controls?

All values in percentage points, with 95% paired schedule bootstrap intervals. Mean reward is trapezoidal AUC divided by 15 updates. All SmolLM2 rows use 8 paired schedules. The raw effects below are small compared with the 2-point threshold for a substantial change.

| Intervention on SmolLM2-135M | Change in mean held-out reward | Pairs favoring first arm |
|---|---:|---:|
| Technical SDF vs untreated, matched pilot | +0.161 [+0.092, +0.257] | 8/8 |
| Technical SDF vs untreated, matched confirmation | +0.177 [+0.052, +0.312] | 7/8 |
| Technical SDF vs untreated, natural confirmation | −0.007 [−0.117, +0.103] | 4/8 |
| Web vs untreated, all dense, matched | −0.093 [−0.172, −0.012] | 1/8 |
| Web vs untreated, all dense, 5× document rate, matched | −0.512 [−0.879, −0.131] | 1/8 |
| Web LoRA retained vs fresh, matched | +0.204 [+0.140, +0.264] | 8/8 |
| Web LoRA retained vs reset on identical model, matched | +0.217 [+0.151, +0.280] | 8/8 |
| Web LoRA merged into dense RL vs untreated dense, matched | −0.075 [−0.156, +0.002] | 2/8 |

![Confirmation on new synthetic technical documents](confirm01/confirmation.png)

The fixed confirmation used 1,024 new document IDs. Their 128-token training prefixes were disjoint across schedules and from the pilot. The task items and code assignments repeated. Reassigning the labels produced no consistent benefit. The matched schedule sign test gave a two-sided p of 0.0703, so the bootstrap and sign test carry different information with this sample. Natural gain AUC was +0.020 [−0.069, +0.112] after accounting for starts. An exploratory paired contrast between matched and natural effects gave +0.185 [+0.094, +0.281] on mean reward and +0.157 [+0.056, +0.264] on gain. See [paired policy interaction](confirm01/interaction.json).

## Why the intervention matters

The task offers four answer letters. If y is the correct answer, expected reward is p[y]. For logits z and parameters θ, the exact gradient is

    ∇θ p[y] = p[y] (∇θ z[y] − Σⱼ p[j] ∇θ z[j]).

The matched policy uses z(θ) − z(θ₀) with the second term held fixed on each prompt. Initially the p terms are identical across every condition. The derivatives of the logits can still differ. Subtraction also changes the objective throughout training. It therefore tests one way in which a document-trained model can react differently to an update, with initial probabilities fixed by construction. It does not simulate ordinary decoding.

Under matching the technical advantage appears on the first held-out step, +0.030 points, compared with −0.007 under unmodified logits. The original four-letter entropy was lower for the technical start (1.028 vs 1.053 nats). Both matched starts had entropy ln 4. A universal increase in initial action entropy cannot explain these findings.

## Adapter state at fixed function

![Paired web document contrasts on the same classification task](adapter01/contrasts.png)

Merging the web adapter into the backbone and resetting the adapter with its own original initialization preserved every tested initial logit. Retaining the trained factors instead gave higher reward on all 8 schedules. The first-step training gain was 15.0% larger than with a fresh untreated adapter. Over 15 steps the held-out mean rose from 27.446% to 27.649% from a common 25% start, equivalent to an 8.3% increase in the gain. The absolute increase is 0.204 points.

With effective weights W + BA and reward gradient G on those weights, the factor gradients are GAᵀ and BᵀG. These depend on A and B even when W + BA is unchanged. After resetting B to zero only the gradient on B is active on the first step. This explains why the function can start identical but follow a different learning trajectory. It does not predict the sign of transfer to a different task without information about how its gradients align. See [factor decomposition](adapter01/INTERACTION.md).

## A second backbone

A distinct Qwen3-0.6B pilot applies one independent full Adam step to each of two training batches per schedule after web adaptation with Adafactor. It uses 4 schedules, with the same categorical reward. The natural held-out gain difference was +8.30 [5.88, 10.73] points, positive in every schedule. The matched difference was −1.16 [−5.16, +2.83]. Before natural RL the web start had lower entropy (1.208 vs 1.269 nats). Its first-order training predictions sometimes exceeded 100 percentage points, well outside the linear approximation's useful range. The one-step measurement is distinct from sustained AUC and should not be pooled. A native process exit and a memory pause required isolated workers. [Recovery verification](qwen03/RECOVERY.md) confirms 32 unique probes and exact transfer of all complete records.

## Audit trail

The laptop completed 120 trajectories of 15 updates on SmolLM2 and 32 independent first-update probes on Qwen. The work used existing local data and weights, with no API spend. [Protocols, records and offline verifiers](README.md) include all null and negative results. Every held-out value refers to conditional letter selection, with no unrestricted generation or measure of reward hacking.
