# Paired LoRA control on the full-weight fixed-batch test

The [full-weight experiment](run01/RESULTS.md) found little difference on held-out replies. This follow-up checks whether the exact same small model and measurement can detect an effect of prior document training through rank-8 LoRA. We froze these comparisons after the full-weight result, before collecting LoRA results.

Reuse all six fixed [proposal batches](run01/events.jsonl), all 42 held-out response pairs, their exact token sequences, and all estimands in [PLAN.md](PLAN.md). Rebuild the original three LoRA document trajectories with 64 Adam steps at 4e-5, checking the order and losses against each archive. Use 1.6e-4 for downstream LoRA as in [the strong free-response run](../gpu/strong/PROTOCOL.md). Each of the 72 cells starts from its assigned weights with fresh Adam. Preserve the GPU safeguards. No sampling, paid provider access or persistent weights.

## Starts within each document seed

The rank-8 additive adapter is BA. Trace the same initialized A from before document training to its descendant A at the end. B starts at zero during preparation. Keep the frozen underlying 135M model identical.

| Name | Input factor A | Output factor B |
|---|---|---|
| fresh | Initialized A | Zero |
| retained | Document-trained A | Document-trained B |
| learned | Document-trained A | Zero |
| size | Original A with each matrix individually scaled to the corresponding learned Frobenius norm | Zero |

Check the three zero-B starts against the same raw model on every saved pre-update log probability. Record the maximum relative norm mismatch and magnitudes of effective matrix updates. Inspect the nonzero adapter's merged policy against the actual end-of-document weights.

## Interpretation

- Retained minus fresh tests the document training recipe within LoRA. It changes initial behavior and optimizer coordinates together.
- Learned minus size tests the effect of document-induced changes in A beyond a per-matrix scalar. Both policies start identical. This contrast is specific to the observed activation patterns, response task and first step.
- Also report learned minus fresh and size minus fresh. Compare retained minus fresh against full document minus full base across the same batches and held-out topics, without comparing absolute movement at the two different learning rates as a causal measure.
- Report the same directional rule, requiring positive movement differences for all three document seeds and both source types, with the paired 95% interval above zero. No adjustment for multiple exploratory contrasts. Do not infer absent effects from intervals spanning zero. A signal here followed by a null in the longer behavioral study would expose differing first-step and multi-step effects. A null in both cannot diagnose whether a larger model would show the effect outside LoRA.
