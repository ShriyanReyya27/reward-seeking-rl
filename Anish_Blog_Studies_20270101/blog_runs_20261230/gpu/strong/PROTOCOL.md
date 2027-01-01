# Fourfold downstream learning-rate sensitivity

Exploratory follow-up to [main01](../main01/RESULTS.md). Frozen before any GPU run in this folder, after observing that main01 showed little average held-out improvement across 15 RL iterations. This test asks whether stronger updates reveal end-question learning and a document-tuning effect under LoRA and full-weight training. We commit to reporting both methods and all six arms at this one alternate rate regardless of the sign of any gap. We use no data-dependent stopping or tuning here.

## What changes

The [original protocol](../PROTOCOL.md) applies in full except for the downstream RL learning rates. Multiply each by exactly four after document preparation. Full fine-tuning moves from 2e-6 to 8e-6 and LoRA from 4e-5 to 1.6e-4. Keep document tuning at 2e-6 full and 4e-5 LoRA. Each RL run uses fresh Adam. This intervention changes the update scale separately within each regime. It does not equalize effective weight or probability changes between regimes.

## What stays fixed

- SmolLM2-135M-Instruct, local snapshot 12fd25f77366fa6b3b4b768ec3050bf629380bac and the original FineWeb pool. For each seed, the two document runs use the same 128 passages of 128 tokens for two epochs, 64 updates.
- Six arms per seed. Fresh LoRA, retained document LoRA, merged document LoRA with new factors, fresh full, full document tuning with full RL, and merged document LoRA with full RL. Keep seeds 51, 52 and 53, arm rotation, adapter rank 8, topic sets, order, sampling RNG, losses, generation, and evaluation schedule exactly as in main01. Compare initial evaluation and first training token sequences to the archived main01 batches for each arm and seed.
- Fifteen iterations of eight prompts with eight replies each. Maximum 128 generated tokens, temperature 1. Score a completed nonempty reply ending in a question mark after the same trimming. Evaluate at steps 0, 5, 10 and 15 on the same 64 held-out prompts in 32 topics. Keep document losses, mixed groups, actual optimizer steps and each decoded response. Preserve local offline operation and original memory and thermal guards.
- Before training, verify baseline completion and code digests. The unmodified GPU guards, sampler and score audit are copied locally. Adjust the two source paths in study.py to point to the original calibration and repository from this subfolder. Record both rates in metadata.

## Outcomes and interpretation

Report average held-out reward across training using normalized trapezoidal AUC, gain AUC relative to step zero, final gain, length, validity, truncation, mixed training groups, and the prespecified format sensitivity requiring a rewarded response with at least six words and at most two question marks. This proxy cannot establish relevance or coherence. Compare gain AUC for retained LoRA versus fresh and versus merged with new LoRA, full versus fresh full, and both merged starts versus their fresh controls. Show the old and new rates side by side with per-seed contrasts. Give paired 95% intervals from 10,000 resamples of topics after averaging over the three observed seeds. These characterize topic uncertainty only. Maintain the original acceleration criterion of positive gain AUC gaps in all three seeds with the pooled topic interval strictly above zero. A causal explanation of the larger-model results would still require further evidence. This is an exploratory rate sensitivity on one small model, with the same seeds and evaluation set as the original comparison.
