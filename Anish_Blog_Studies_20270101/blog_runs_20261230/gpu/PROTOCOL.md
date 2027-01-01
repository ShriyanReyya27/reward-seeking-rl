# Free-response local LoRA and full-weight study

Frozen after development support calibration, before document tuning or RL. Source snapshot and code digests are in each run's meta.json. The target is SmolLM2-135M-Instruct for continuity with the earlier local optimization pilot and to permit full-weight training. Any result is limited to this model, dose, style task and settings.

## Training and evaluation

Calibration01 selected generic conversational replies. Sixteen development topics are excluded. We shuffle four prompts per training topic without replacement and draw 120 prompts per seed. The test set has 32 disjoint topics with two prompts each. The wording templates are shared, so this measures held-out topics only. The prompts ask for a brief reply without specifying the punctuation target. The only rewarded event is a completed nonempty reply ending in a question mark after removing trailing markup. Truncations score zero. Keep full decoded responses, generated tokens and flags. Also count question-ending replies with at least six words and at most two question marks as a sensitivity check. This check cannot guarantee semantic quality.

Three independent seeds 51–53 determine sampled documents, training topic order, adapter initialization and response sampling. All arms within seed use matched input draws and common sampling RNG seeds. Within seed and across evaluation checkpoints each test prompt uses the same random stream position. All downstream conditions receive 15 iterations of 8 prompts × 8 free samples, 128 new tokens, temperature 1 and no vocabulary restriction. We sum completion token log-probabilities against the sample's group-centered reward, with no KL or length normalization. No gradient for constant-reward groups. Skip the optimizer step if no variance and report actual steps. No calls to cloud models or training APIs.

The GPU sampler uses a fixed KV cache, BF16 and independent exponential-race categorical draws. First check deterministic replay and mean next-token KL below 0.002 nats against uncached teacher forcing at positions 1, 9, 41 and 96 on development prefixes. The training model stores FP32 weights and uses BF16 autocast for its teacher-forced loss. Slight numerical differences between cached and uncached paths are possible. Log exact initial sampling logits agreement for matched starts using a four-prompt subset. Log training memory and temperature regularly, waiting if temperature reaches 84°C or other apps leave insufficient memory. Save results only, without large model copies on disk.

## Comparisons

Use the same FineWeb pool as SP4. For each document-tuned condition use 128 matched passages of 128 tokens, shuffled each of two epochs, batches of 4 for 64 optimizer steps. Rank 8 LoRA with scaling 1 on all 210 block projections uses 4e-5. For full-weight training including tied embeddings use 2e-6. Both follow the earlier local optimization pilot. Rates are held fixed within method across preparation conditions, with fresh fused Adam (betas 0.9, 0.999, epsilon 1e-8, no weight decay) at every RL start. Initial document orders must agree. The six arms rotate order across seeds.

| Name | Document initialization | Downstream |
|---|---|---|
| base_L | None | Fresh LoRA |
| web_L | LoRA on documents | Retain that LoRA |
| merged_L | Same document LoRA merged | New zero-output LoRA |
| base_F | None | Full weights |
| merged_F | Same document LoRA merged | Full weights |
| web_F | Full weights on documents | Full weights |

Report the held-out rate at 0, 5, 10 and 15, trapezoidal area divided by 15, the same average minus the starting rate (gain AUC), final change, response length, completion validity, and mixed training groups. Compare web_L against base_L for replication, web_L against merged_L for an adapter-history contribution at fixed initial function, merged_L and merged_F against their base controls, and web_F against base_F as the direct non-LoRA test. Report every seed and paired topic intervals with 10,000 draws after averaging the observed seeds. Task intervals cannot replace independent training replicates.

A consistent acceleration requires positive gain AUC in all three seeds and a pooled topic interval above zero. Also show the unadjusted level AUC and any reversals due to starting differences. If document LoRA fails to replicate here, null full-weight findings cannot identify the cause in the earlier models. A positive full/full finding would be evidence against a strict LoRA requirement in this setting. An effect of retaining factors and a separate full/full effect can coexist.

