# How predictable is the first RL step?

**A factor of 2.965 calibrated on two batches predicted a 2.990× stronger response on three other batches.** Slowing the adapter that had seen web text brought the average response to within 1.6% of the fresh reference. Accelerating the fresh adapter matched the document reference to within 0.7%. The outcome here is the change in training log likelihood weighted by signed advantages, called J. We did not multiply the actual reward by three.

## Prospective test

On Nemotron-3.5 Lightning, we started from the same initial A, took the two-epoch FineWeb descendant of A, restored each matrix norm, and set B to zero in both conditions. Both copies use the exact same starting model in function space and fresh optimizer moments. We measured the web-to-fresh J ratio on two old batches with mixed rewards and froze a correction k. We then tested the following predictions on three different recorded batches. [Fixed design](LOCAL_TEST.md) · [Code](probe.py) · [Results](probe_summary.csv)

| Numerator / denominator of J | Predicted ratio | Batch 10 | Batch 11 | Batch 12 | Sum / sum |
|---|---:|---:|---:|---:|---:|
| Document A / fresh A | 2.965 | 3.061 | 3.015 | 2.898 | 2.990 |
| Document A at 1/k rate / fresh A | 1 | 1.049 | 1.004 | 0.995 | 1.016 |
| Fresh A at k rate / document A | 1 | 0.983 | 1.024 | 0.975 | 0.994 |
| Fresh A at k rate / fresh A | 2.965 | 3.009 | 3.087 | 2.825 | 2.971 |
| Document A at 1/k rate / document A | 0.337 | 0.343 | 0.333 | 0.343 | 0.340 |

There were twelve one-step runs. The standard rate was 0.00004. Each batch used the first eight groups of eight responses from an archived fresh step-zero batch, retaining groups with zero reward variance. Within batch the verifier requires identical pre-update token log probabilities across configurations. It independently recomputes both training and evaluation J from the raw arrays. These are three checks of one document-training history on one reward. The multiplier was estimated from data. The functional relationship below has a separate test that needs no calibration.

## Why a model with identical predictions can respond differently

For a frozen layer W₀, define W = W₀ + sBA. Let F be a sum of advantage-weighted log probabilities and G its gradient with respect to W. With shared factors, accumulate their gradients over every use. The chain rule gives

    g_A = s BᵀG          g_B = s G Aᵀ
    ΔF ≈ η Σᵢ gᵢ² / (|gᵢ| + ε) ≈ η ‖g‖₁

The first approximation is a linearization for bias-corrected Adam ascent with zero moments and no clipping or decay. The second assumes ε is small on coordinates that contribute appreciably. At B = 0 the A gradient vanishes. The same effective model can therefore respond more strongly to the same training examples when A has directions that give a larger projected gradient. Matching each matrix norm does not fix this quantity. This explains how the response changes. It leaves a further question of why language modeling learns these particular directions.

Rescale A by c and B by 1/c. The effective weight stays fixed, but the two gradients scale reciprocally. Summed across layers the prediction is J(c) ≈ η(‖g_A‖₁/c + c‖g_B‖₁) for c > 0. Consequently J(2) + J(½) ≈ 2.5 J(1) without estimating either gradient norm. The four earlier tests missed by 0.13–4.46%. [Earlier predictions and data](../geometry/PROJECTION.md)

## Why J and generalization can separate

Let h be the gradient for other examples in the same parameter coordinates. The corresponding first-order change is η Σᵢ hᵢ gᵢ/(|gᵢ|+ε). Its sign can be either positive or negative. On the three sets of other prompts the total J was +43.66 for fresh and −29.08 for document A. Rate-matched J on the training batches still left +21.32 for slowed document A versus +43.66 for fresh, and −6.81 for accelerated fresh versus −29.08 for the document reference. These are noisy sums over a few prompt groups. They do not establish negative transfer.

An exploratory check concatenated changes in token log probabilities across all 231,617 training tokens and 212,619 evaluation tokens. The accelerated fresh versus original document comparison had cosine 0.75 in training and 0.60 on evaluation. The slowed document versus original fresh comparison had cosine 0.57 and 0.52. Even the same underlying adapter at two rates has cosine around 0.5–0.6 on this measurement. That makes it inappropriate to attribute the entire disagreement to learned directions. This is a comparison along sampled trajectories only. [Code](vector_check.py) · [All subsets](vector_check.csv)

**Practical implication.** A fixed collection of prompts, sampled replies and advantages can diagnose and roughly equalize how strongly the first step fits those replies. Measure this separately from initial accuracy, entropy and the learning curve. A uniform learning rate across groups may correspond to very different local reinforcement, and a matched scalar response still leaves room for substantial differences on new answers. [Learning-curve test](PLAN.md)
