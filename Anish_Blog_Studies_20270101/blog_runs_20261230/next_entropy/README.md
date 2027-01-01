# Does more entropy explain faster reward fitting?

**Lightning has a genuine increase in sampled surprise after ordinary FineWeb document training. That increase is unnecessary for faster question-ending RL in the controlled LoRA experiment.** Changing only the trained input directions of a zero-output adapter leaves every initial next-token distribution unchanged. It nearly triples the same-batch first-step response and raises held-out reward after 15 steps from 25.0% to 47.6%. The evidence concerns fitting a formatting proxy. It does not measure user satisfaction or a preference for reward.

This is an exploratory, offline follow-up using existing runs. The three downstream seeds share one document-training history. The equal-policy intervention establishes a route for acceleration. It leaves open the share of the original FineWeb effect due to this route or to exploration.

## Output diversity and reward diversity separate immediately

Step 0 is the first training batch before updating. For each arm there are 96 groups, each with eight completions, over seeds 10–12. Paid reward is one for ending in a question. The variance is the mean unbiased sample variance of this binary reward within each prompt.

| Initial condition | Paid | Mixed groups | Variance | Mean tokens | At cap | Nats per completion | Nats per token |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fresh LoRA | 16.7% | 43.8% | .105 | 1,114 | 0.26% | 238 | .213 |
| FineWeb retained | 6.0% | 30.2% | .052 | 966 | 0.78% | 776 | .803 |
| Same initial A, trained 626 steps, B reset and A norms restored | 19.3% | 43.8% | .108 | 1,110 | 0% | 237 | .213 |

FineWeb minus fresh is +.590 nats/token (95% task interval +.511 to +.681), **−13.5 points** of mixed groups (−23.1 to −4.3) and −.052 of variance (−.074 to −.032). Even restricting to finished 500–1,500-token completions with a parsed reasoning section gives .593 vs .211 nats/token (339 vs 639 replies). This is a descriptive composition check. Different styles and content remain possible explanations. The A-only contrast is −.00016 nats/token (−.00267 to +.00247). Equality follows from the adapter construction, independently of sampling noise.

| Mixed groups at training step | 0 | 1 | 2 | 5 | 10 | 14 |
|---|---:|---:|---:|---:|---:|---:|
| Fresh | 43.8% | 33.3% | 43.8% | 35.4% | 45.8% | 51.0% |
| FineWeb | 30.2% | 31.3% | 39.6% | 51.0% | 71.9% | 87.5% |
| Trained A only | 43.8% | 34.4% | 44.8% | 49.0% | 50.0% | 56.3% |

The original SP4 Lightning runs show the same crossover. FineWeb vs fresh started at 33.3% vs 38.5% mixed and .049 vs .085 variance, reaching 92.7% vs 40.6% mixed at step 10. The old records lack sampled token log probabilities. Only the recent geometry runs support the token analysis. Later mixed-group coverage can be a consequence and a reinforcer of learning. It cannot explain a difference on identical initial training data.

## Why the two kinds of entropy can move differently

Let the realized token sequence Y include internal reasoning, final text and the stop event or cap. For deterministic binary reward R, the identity H(Y|X) = H(R|X) + H(Y|X,R) allows a lot of variation within either outcome. The reward term is bounded by ln 2 ≈ .693 nats per completion. For perspective, the estimated FineWeb excess is 538 nats per completion. Almost all extra sequence uncertainty must be within outcomes if the sampled probabilities are well calibrated. This does not exclude a meaningful change in the small reward-relevant portion or in the gradients. With eight samples, the expected sum of squared centered advantages conditional on a prompt is 7p(1−p), where p is its success probability.

One way to assess where the extra surprise sits is a **hypothetical exponential tilt**, qβ(y|x) proportional to π(y|x) exp(βR(y)). Put S = −log π(Y|X), L = emitted length, h = E[S]/E[L]. Let V, C and D denote prompt averages of within-prompt Var(R), Cov(R,S) and Cov(R,L). At β = 0, differentiating the normalized distribution gives

    d E[R] / dβ = V
    d H(Y|X) / dβ = C
    d H(Y|X) / d E[R] = C/V
    d h / d E[R] = (C − h D)/(V E[L]).

Step-0 C/V estimates are −373.3 nats per unit reward for FineWeb and +0.4 for fresh. The contrast is −373.8 (task interval −548.4 to −189.0), negative in all three seeds. The token-rate slope difference is also negative at −.265 (−.428 to −.134). Thus a small tilt toward question endings on the original FineWeb trajectories would initially favor **less** surprising sequences, about 3.7 fewer nats per completion per percentage point gained locally. This is a derivative under the hypothetical tilt, conditional on logged probabilities matching the sampler. It makes no prediction that an actual Adam update must reduce entropy. The size of an optimizer step depends on parameterization.

## Equal starting distributions, different responses to the same batch

With W = W₀ + sBA and B = 0, changing A preserves every output distribution while changing the B gradient to s(∂loss/∂W)Aᵀ. The lineage experiment trained A from the exact fresh adapter and restored its original Frobenius norm separately per matrix or expert. In the fixed-batch runs all sampled pre-update log probabilities are bitwise identical within each matched pair. The two batches each have eight selected mixed prompts with eight trajectories. They are diagnostic batches.

As an extra sensitivity check, let a be the within-prompt centered reward vector and Δ the observed per-sequence change in log probability. For each prompt separately project a onto the centered columns (L, S, S/L) using least squares, giving Pa. The exact split of the observed update projection is

    J = aᵀΔ = (Pa)ᵀΔ + (a−Pa)ᵀΔ.

| First-step ratio between arms | J, batch 1 / 2 | Residual projection, batch 1 / 2 |
|---|---:|---:|
| Trained A only / fresh | 2.98× / 2.94× | 2.95× / 3.00× |
| Learned directions / matched norm | 3.10× / 3.01× | 3.23× / 3.06× |
| Shared directions / sign control | 2.58× / 2.65× | 2.64× / 2.72× |
| Reciprocal FineWeb scales 2 / 0.5 | 3.26× / 3.46× | 3.29× / 3.58× |

For the first pair the residual retains 59.6% and 50.8% of the original squared advantage mass. Large ratios survive removing linear length and surprise components from the **readout**. We did not retrain with residualized rewards. Nonlinear effects, downstream exploration and answer-quality changes remain possible. These are response ratios on the fixed batch, separate from actual held-out scores. In the reciprocal-scale pair, held-out reward ended at 88.5% vs 22.9%, with surprise .486 vs 1.061 nats/token. Scale and information in the input factors can both matter.

## Measurement and reproduction

The 684 recent compressed logs provide 138,240 training and 13,824 held-out completions across 12 arms. Every task reward was reconstructed, all sample lengths matched the saved log-probability vectors, and reward, cap and mixed-group summaries were checked against the run logs. Temperature was one. We estimate h using pooled sampled surprise divided by pooled emitted tokens. When on-policy log probabilities are accurate this estimates a length-weighted average conditional entropy over visited prefixes. We have no full vocabulary distributions. The visible segment conditions on prior generated reasoning even when the user sees only the answer. Exact answer collisions on long responses are too scarce to recover semantic entropy.

As a coarse check, two independent completions with identical prefixes have next-token match probability Σp². This is also the expected reported probability of a sampled token. Through the first mismatch or 64 tokens, initial observed vs predicted collision rates were 96.44% vs 96.48% fresh and 91.89% vs 91.95% FineWeb. Some later discrepancies exist, including −0.22 points for FineWeb at step 1. This checks one early-prefix moment only. Intervals resample paired prompt clusters, retaining repeated prompts across the three seeds (3,000 draws, 4,000 for collision diagnostics). They condition on the observed runs.

To reproduce locally, copy the four Python scripts to an empty sibling of this folder, preserving relative paths to ../geometry and ../dynamics/features.json. Use the t43 Python environment with NumPy and orjson. The order is extract.py, analysis.py, fixed.py and calibrate.py. Each writes exclusively. No model or provider is needed.

- inputs.json and fixed_inputs.json store input hashes. groups.csv stores reduced prompt statistics.
- steps.csv, steps_seeds.csv and paired.csv store estimates, seed results and conditional intervals. Training t is before update t+1. Test t follows t updates.
- archived.csv uses the previously audited SP4–7 extraction at dc3af4b. Its token counts are geometric averages.
- orthogonal.csv stores the projection decomposition. The table uses per_prompt3. Pooled and nested projections are included.
- prefix.csv, responses.csv, calibration.csv and strata.csv contain the probability checks and descriptive length restrictions. No raw answer or reasoning text is reproduced here.
