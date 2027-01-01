# Full-weight update on Qwen3-0.6B

**The matched effect was inconsistent across schedules and batches.** Mean change from the web documents was -1.1622 [-5.1561, +2.8316] percentage points on held-out items. The natural-policy estimate was +8.3013 [+5.8757, +10.7269]. The outcome is the extra gain from one RL step. This has a different unit of comparison from a full learning curve.

## Design

Each of four document and task schedules compares 128 web documents with an untouched start. Each start receives a fresh Adam step on 8 classification prompts. We restore the initial parameters before using an independent second batch. Both tested policies use only A, B, C and D as actions. The natural policy leaves their logits intact. Matching subtracts the initial logits on each prompt before normalization so that every action starts at 25%. We optimize the exact expected reward over four actions. Every update uses all 596,049,920 parameters with no adapters.

The primary readout is the change in probability assigned to the correct letter on 48 different subjects with new prompt wording and the same code. The shifted-code test replaces every category's letter and tests whether the change follows the new key. We average the two batch contrasts before summarizing schedules.

## Results

Values in percentage points. Intervals use the 2.5th and 97.5th percentiles of all 256 equally likely ordered draws of four paired schedules with replacement. Four schedules give a weak description of uncertainty. Their different code assignments and repeated held-out items limit generalization.

| Policy | Held-out gain contrast | In-batch gain contrast | Shifted-code gain contrast |
|---|---:|---:|---:|
| Matched | -1.1622 [-5.1561, +2.8316] | -4.3041 [-11.8019, +0.1057] | +1.2747 [-3.0899, +5.6393] |
| Natural | +8.3013 [+5.8757, +10.7269] | +5.4245 [-0.9010, +11.7501] | +1.5818 [-7.7399, +10.1750] |

| Policy | Schedule 71 | 72 | 73 | 74 | Batch 1 mean | Batch 2 mean |
|---|---:|---:|---:|---:|---:|---:|
| Matched | -5.2451 | -5.0672 | +0.2133 | +5.4500 | +1.7373 | -4.0618 |
| Natural | +5.2035 | +9.4236 | +12.0302 | +6.5479 | +9.0813 | +7.5213 |

The sign rule asks whether the mean held-out improvement from documents is positive in all four schedules and both batch positions. The negative rule is symmetric. Neither sign test establishes practical magnitude.

| Policy | Start | Held-out before (%) | After (%) | Mean entropy before (nats) | In batch predicted gain (pp) | In batch actual (pp) |
|---|---|---:|---:|---:|---:|---:|
| Matched | Base | 25.0000 | 79.8953 | 1.3863 | 131.2392 | 67.2186 |
| Matched | Web | 25.0000 | 78.7330 | 1.3863 | 98.5105 | 62.9144 |
| Natural | Base | 28.6548 | 59.6956 | 1.2692 | 146.2747 | 46.9781 |
| Natural | Web | 30.1622 | 69.5043 | 1.2075 | 102.8257 | 52.4026 |

## Interpretation and verification

A fresh Adam ascent step has coordinate update ηg/(|g|+ε). The first-order prediction in the training batch is the dot product between g and this update. Nonlinear movement in the parameters can make the observed reward change different. No first-order approximation enters the outcome.

Qwen's document phase used PyTorch Adafactor with relative rate 4e−4 and one epoch (16,256–16,256 supervised tokens per schedule). The SmolLM2 study used two epochs and Adam. The Qwen study uses its own chat template with thinking disabled. These are distinct experiments. A one-step categorical test cannot settle whether the original large-model free-response effect depends on LoRA.

The local pilot ran for 10.17 minutes with PyTorch peak allocation of 6.86 GiB, minimum sampled free system memory of 1,517 MiB and maximum sampled GPU temperature of 84 °C. No API use. Checks include the exact source and task hashes, document order and token counts, an Adam reference test, complete paired logits, restoration checks and offline recomputation of expected reward.

[Protocol](../QWEN_PLAN.md) · [Training code](../qwen_continue.py) · [Analysis](../qwen_analysis.py) · [Cell results](cells.csv) · [Summary](analysis.json)
