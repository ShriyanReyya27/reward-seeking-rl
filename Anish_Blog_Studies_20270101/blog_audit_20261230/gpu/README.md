# What survived full fine-tuning on the laptop?

**Keeping a trained LoRA gave a small advantage on the local decision task. Resetting its factors while preserving its function largely erased it. Full fine-tuning at both stages showed no consistent extra boost from documents.** The size here is far smaller than in the free-response Nemotron experiments. Treat this as a controlled test of one mechanism.

## What we ran

SmolLM2-135M-Instruct, 134,515,008 parameters on an RTX 5070 Ti Laptop GPU. Web adaptation uses 128 × 128-token passages from the project's original filtered FineWeb corpus, twice. All 210 attention and feed-forward projections get rank-8 LoRA. Full fine-tuning updates the entire model including tied embeddings. Adam starts fresh at every phase. See [frozen local plan](PROTOCOL.md). Runs took 406 seconds and peaked at 4.67 GB allocated in PyTorch.

The language model chooses A or B between a question and a statement to close an introduction. We reward asking the question. It receives eight sampled actions per prompt, 16 prompts per step, and a group-mean baseline. Both answer orders occur within each batch. Evaluation uses 16 different topics, two new wordings, and both answer orders. Reward is the exact conditional probability of the correct choice. We use 15 updates and evaluate after every update. Models use independent preparation seeds and matched task orders and draws within each seed.

The first attempt stopped on loading tied model weights before training. Trial 02 restores the tied head explicitly and completed. All six main arms and three diagnostics per seed were retained. No persistent model checkpoints were needed.

## Held-out learning

Mean level averages the reward curve from 0 to 15 using the trapezoidal rule. Gain AUC subtracts that arm's own starting probability. Contrast entries below are percentage points.

| Document effect within method | Seed 41 gain AUC | Seed 42 | Seed 43 | Mean gain AUC | Mean level difference |
|---|---:|---:|---:|---:|---:|
| Keep web LoRA vs fresh LoRA on base | +0.179 | +0.218 | +0.151 | +0.183 | +0.161 |
| Keep web LoRA vs merge and reset | +0.228 | +0.162 | +0.132 | +0.174 | +0.174 |
| Merge web LoRA and reset vs base with fresh LoRA | −0.050 | +0.057 | +0.019 | +0.009 | −0.013 |
| Full web fine-tuning vs none, both full RL | −0.207 | −0.111 | +0.115 | −0.068 | −0.047 |
| Merge web LoRA vs none, both full RL | −0.177 | −0.229 | +0.166 | −0.080 | −0.102 |

The local directional replication rule held for LoRA in all seeds. This is a small effect on a small number of evaluation contexts. The full training differences straddle zero. They cannot establish equivalence. Full RL made substantial progress in both conditions. The learning rates and numbers of trainable parameters differ between methods, so the valid comparisons are within method.

The A/B constraint matters. The mean unrestricted probability assigned to the two letters at evaluation declined from about 42% to 38% with LoRA and 19–20% with full training. Conditional choice improved while unconstrained formatting may have deteriorated. We did not test natural free generation here.

## How a single step can change while all initial predictions stay fixed

Write the effective weight as W = W₀ + BA. A fresh adapter has B = 0. If G is a training loss gradient with respect to W, the gradients of B and A are GAᵀ and BᵀG. When B is zero, A receives no first update, yet A determines which components of G can change B. A learned projection can carry information across stages even if its forward effect is removed.

For fresh Adam without weight decay, write g for the training loss gradient in parameter coordinates and h for the gradient of expected held-out reward. The first-order prediction is

    predicted held-out gain = −η Σᵢ hᵢ gᵢ / (|gᵢ| + ε).

This cross-task dot product tests whether the update points in a useful direction. The own-batch loss improvement would instead use the training gradient on both sides. They need not agree. Replacing A by cA and B by B/c leaves BA fixed. Away from epsilon-sized coordinates, the B contribution scales by c and the A contribution by 1/c. This gives a quantitative intervention with no change to initial behavior.

| LoRA condition | First step predicted, pp | Observed, pp |
|---|---:|---:|
| Fresh | 0.167 | 0.163 |
| Web retained | 0.205 | 0.199 |
| Web merged, fresh adapter | 0.171 | 0.167 |
| Web A with B zero, base function | 0.195 | 0.189 |
| Web with c = ½ | 0.112 | 0.110 |
| Web with c = 2 | 0.400 | 0.379 |

The last two conditions differ by about 3.46× in first-step movement. This is a controlled parameterization effect. The natural web-vs-fresh first-step difference is only 1.22×. The intervention alone cannot explain what web training naturally changes.

## Follow-up on the learned direction

The [follow-up plan](ORIENTATION_PLAN.md) separates scale from direction. At the exact base function with B zero, the trained A's overall Frobenius norm grew only 0.47%. The predicted average first-step increase was 0.1674 points with random A, 0.1682 with the same random projection scaled to match the trained matrix norms, 0.1947 with the learned A and 0.1684 when we shuffled the learned change across input features. Reflecting the change about initialization gave 0.1515. The learned direction beat all 20 permuted directions in each of the three seeds. These are gradient predictions. Actual updates were run for the original and trained A, as shown above.

This is evidence for directional alignment in a specific first update. The performance advantage after 15 updates was much smaller than the free-response effect. The result motivates testing what happens when the learned projection is retained, shuffled, or reset over the entire learning curve in the larger models.

## Reproduction

Use the original project layout with the team checkout at rhys-direction-publish and dc3af4b locally available. The model snapshot is identified in trial02/meta.json. The tested environment was Python 3.12, PyTorch 2.14.0+cu130 and Transformers 5.5.4. Run pilot.py with a new output folder name, then verify.py against the saved trial02 folder. orientation.py uses the exact same starting recipe for its auxiliary probe. All trial02 files contain numeric results, with data and code digests and per-task probabilities. The environment and corpus paths are local to this Windows workspace.
