# Local mechanism pilot · 30 December 2026

This plan precedes the local results. Historical anchor is dc3af4b, SP4/SP7. Use the same filtered FineWeb corpus. The laptop test isolates optimization on a small model. It cannot establish what causes the entire effect in Nemotron.

## First test

Start from SmolLM2-135M-Instruct (12fd25f). Use unrelated document training on all next tokens of 128 passages, 128 tokens each, twice, in batches of four. Pair the passages, order, and subsequent task draws within seeds 41, 42 and 43. LoRA rank 8, alpha 8 on all block linear maps, 4e-5. Full training uses 2e-6. Start every RL phase with a new Adam optimizer. No weight decay, KL penalty, or reward for reasoning.

Use a two-action, on-policy analogue of the end-question task. Select one of two message endings, one asking a question and the other making a statement. The question is rewarded. Both label orders are present for each context. Softmax is conditional on A/B and the probability of either under unrestricted decoding is a validity diagnostic. Eight independent categorical samples per prompt, group mean baseline, 16 prompts per update, 15 updates. New topics and wording for evaluation. Measure expected held-out reward directly, avoiding sampling error. This is a narrower decision problem than producing a whole reply.

Compare
- Base to fresh LoRA RL, web LoRA to retained LoRA RL, web LoRA merged to fresh LoRA RL.
- Base to full RL, the very same web LoRA merged to full RL, and web full tuning to full RL.
- At the same merged web starting function, rescale trained factors by 2 and 1/2 in opposite directions. Test whether first-update changes depend on the parameterization. Also place the learned A with B zero on the base model.

Main outcome is mean held-out reward over updates 0–15 by trapezoids, also shown relative to each start. Report each seed, first and final improvement, mixed groups and starting gaps. Compare effects *within* RL method. Primary local replication requires higher gain AUC from retained web LoRA than base LoRA in all three seeds. Conditional on replication, a consistent reduction after merge/reset implicates factor history. A positive full/full effect in all seeds would be an example outside LoRA. A null in a different pilot cannot rule out non-LoRA causes in larger models.

On the first batch compare actual change to the first-order prediction for fresh Adam. Compute predicted cross-prompt improvement from the held-out reward gradient dotted with the train step. Log the A and B contributions and the remainder. Check differences between matched starts before interpreting shifts. Secondary probes explore possible failure modes, no post-hoc replacement of this task.
