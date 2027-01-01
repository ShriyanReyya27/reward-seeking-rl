# LoRA control on the same routing schedules

This is a follow-up experiment specified after the first six of eight SmolLM2 full-weight schedules gave small mixed results. It uses the same 8 assignment and document histories as main01. It is an exploratory test of whether this conditional classification task detects any LoRA advantage. The earlier model and task choices were made independently.

## Intervention

Use the local cached SmolLM2-135M-Instruct snapshot and its exact original chat template. Update no embeddings or layer normalizations in any adapter cell. Every transformer attention and MLP matrix is parameterized by W + BA with rank 8, scaling 1, Kaiming-uniform A, zero initial B and no dropout. Use the same seeds for random A, document selection and RL routing assignment as in the paired study. All four starts follow the archived held-out and in-batch schedules.

| Start | Document phase | RL parameters |
|---|---|---|
| Fresh | None | Initial A with zero B |
| Retained | LoRA | Both factors retained from the document phase |
| Reset | LoRA | Merge document factors into W, reset A to the original seed and B to zero |
| Dense | LoRA | Merge the same document factors into W, update all weights |

The fourth start uses the exact untreated dense baseline from main01. The three web conditions must produce identical initial logits on every routing prompt, before subtracting frozen logits. The fresh condition must match the untreated dense model before subtraction. Validate factor checksums against the deterministic document initialization. Reinitialize Adam in every RL cell, with betas (0.9, 0.999), epsilon 1e−8, no weight decay, no clipping. Document LoRA uses 64 Adam updates at 4e−5. RL on adapters uses 1.6e−4 and dense RL 8e−6. These are the respective stronger local rates used previously in next_gpu. Adapter gradients and optimizer coordinates differ from full weights, so raw rates and raw levels are not directly comparable between parameterizations. The primary comparisons are differences within a parameterization.

As in main01, train with exact conditional letter rewards for 15 updates of 8 prompts each. Subtract frozen initial logits before softmax in every cell. This forces initial offered probabilities to 25%. Use all 48 held-out prompts and the shifted-code version at updates 0, 1, 5, 10 and 15. Preserve the codebook, order, document passages, tokenization, withheld subjects and prompt texts. Validate both initial probabilities and all raw item-level scores offline. Keep the first update's predicted and actual effects separately on the training batch and held-out items. The environment only measures a classification response under an experimental policy constraint. It does not estimate reward hacking.

## Decision and reporting

Primary comparison is the matched held-out reward AUC of retained versus fresh, trapezoidal over 0, 5, 10 and 15, divided by 15. Report retained versus reset to identify the contribution of adapter coordinates at identical policy, reset versus fresh to identify any remaining model effect after resetting, and dense after LoRA documents versus untouched dense to test transfer into full-weight RL. For each show all paired differences, paired schedule and stratified item bootstrap intervals, first-step changes and shifted-code measurements. Include the all-dense-low and all-dense-high contrasts as context. Use the same descriptive rule as the previous studies, 6 out of 8 schedule effects in one direction and a 95% paired schedule interval excluding zero, with a 2-point magnitude threshold for substantial effects. Flag weaker evidence and null results. Do not select a favorable term post hoc.

A retained benefit disappearing on reset supports an adapter-state contribution in this task. A reset benefit persisting in dense RL suggests a change to the underlying model sufficient for downstream transfer under these rates. An uplift without SDF adapters specifically would require both stages to be dense. A lack of uplift even with retained LoRA leaves the cause of the larger free-response result open.

## Resources

Use the existing thermal and VRAM guards, including at transition points. Do not start until the Qwen comparison has ended. No external services, paid usage or weights written. Preserve any failed or partial records.
