# Testing LoRA geometry on the original Lightning model

Purpose. Test a causal explanation for amplified update response using the actual Nemotron-3.5 Lightning adapter. Vary only the numerical representation of the very same policy. Test impact on the previously measured first update, then whether the explanation persists over repeated identical gradient inputs. Keep the separate free-response tests for behavior under RL. New runs are diagnostics of how training responds to a fixed signal.

## Derivation and prediction

For a layer with update BA and scaling absorbed into the gradient, replace A by cA and B by B/c. The product stays identical. Given the same induced gradient G on the product, the two factor gradients scale as 1/c and c. With a fresh Adam state, negligible epsilon and a locally linear response, the increase J in the weighted training log probability is approximately

    J(c) / eta = ||grad_A||_1 / c + c ||grad_B||_1.

Thus J(2) + J(1/2) = 2.5 J(1), with no fitted parameters. This also holds in first order for a signed transfer projection onto another batch, though its terms need not be positive. A finite epsilon changes the terms through x²/(|x|+epsilon). Nonlinear steps, clipping, floating point, routing and stochasticity can all matter. Check a lower step size if the primary test misses. Do not fit away departures.

## Fixed tests

Use the archived SP7 active groups from b0 and b1. In each direction train on the first 8 groups and score on those and 8 from the other batch, filtering duplicate training prompts out of the latter. Save prompt hashes. Follow SP7 with current detached log probabilities and group-centered advantages under importance sampling. Use Adam at 4e-5, one update, no KL. Log weighted sum of changes J, signed holdout J, held-out changes on the last 12 tokens and all per-response log probability changes. Analyze within each direction.

Compare the untouched web adapter with a roundtrip web adapter and two reciprocal rescalings. Use an exact power of two. Verify F32 input products by invertibility and check baseline logprobs on server before analyzing post-step effects. Include an independent duplicate of the exported identity as a numerical-noise reference if needed. Report signed error relative to the 2.5 prediction on the same batch. Within 10% in both directions is strong agreement at this one step. Report larger errors too. Report held-out projection separately with no divide-by-near-zero claim.

Use the fresh initialization, its reciprocal scales, and web A with zero B versus fresh A matched to each web matrix's Frobenius norm and zero B. These must all start as the base function. For a single nonzero factor the prediction simplifies to J(c) = c J(1) if A is nonzero. Reverse factor names if applicable. Compare the fresh and web-adapted directions with equal norm and identical output to isolate initial orientation from scale. If the architecture shares factors, apply one transform to every sharing group or document omissions.

The disjoint transfer, behavioral test and policy calibration remain separate. A successful projection prediction alone cannot explain the original GLM or Nemotron learning curves. Downstream follow-up must test whether the intervention shifts those curves.

## Guardrails

Only small external adapters go in the non-synced user cache, one per source and one transient upload. Keep the data, hashes, small measurements and time-limited Tinker paths in this folder. Never download a base model. Independent $60 upper budget for fixed-batch work including a potential reduced-step check. Pause on billing errors. Never retry an ambiguous training request.
