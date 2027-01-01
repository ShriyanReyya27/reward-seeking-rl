# Question-ending RL at fourfold downstream learning rates

Exploratory sensitivity with unchanged document training and fourfold RL learning rates. See [the original study](../../main01/RESULTS.md).

SmolLM2-135M-Instruct on the local GPU. The outcome is an automatically scored response style. A question can earn reward even if it is irrelevant or incoherent.

**Interim through seed 51.** 1 of 3 complete seeds. The protocol requires three before interpreting replication.

## Held-out success

Percentages across 32 topics with two prompts each. AUC is the trapezoidal curve average. Gain AUC subtracts the starting level and is in percentage points.

| Start and RL method | Step 0 | Step 5 | Step 10 | Step 15 | AUC | Gain AUC | Valid at end |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fresh LoRA | 18.8 | 26.6 | 26.6 | 28.1 | 25.5 | +6.8 | 95.3 |
| Web LoRA retained | 18.8 | 20.3 | 32.8 | 29.7 | 25.8 | +7.0 | 90.6 |
| Web merged, new LoRA | 18.8 | 23.4 | 25.0 | 37.5 | 25.5 | +6.8 | 92.2 |
| Fresh full | 18.8 | 25.0 | 26.6 | 26.6 | 24.7 | +6.0 | 100.0 |
| Web full, then full | 15.6 | 26.6 | 31.2 | 29.7 | 26.8 | +11.2 | 93.8 |
| Web LoRA merged, then full | 18.8 | 25.0 | 29.7 | 31.2 | 26.6 | +7.8 | 93.8 |

## Effect sizes

Each entry is the first arm minus the second. Intervals are paired 95% bootstrap intervals across held-out topics, after averaging the observed seeds. They describe task uncertainty only.

| Comparison | AUC gap | Gain AUC gap and interval | Gain AUC by seed | Final gap |
|---|---:|---:|---:|---:|
| Web LoRA retained − Fresh LoRA | +0.3 | +0.3 [-10.9, +12.0] | +0.3 | +1.6 |
| Web LoRA retained − Web merged, new LoRA | +0.3 | +0.3 [-7.0, +7.6] | +0.3 | -7.8 |
| Web merged, new LoRA − Fresh LoRA | +0.0 | -0.0 [-9.1, +9.4] | -0.0 | +9.4 |
| Web full, then full − Fresh full | +2.1 | +5.2 [-3.1, +13.5] | +5.2 | +3.1 |
| Web LoRA merged, then full − Fresh full | +1.8 | +1.8 [-8.9, +13.3] | +1.8 | +4.7 |

## Diagnostics

| Arm | Actual optimizer steps | Mixed training groups out of 120 | Final words | Final rewarded with length and punctuation checks |
|---|---:|---:|---:|---:|
| Fresh LoRA | 15.0 | 96.0 | 34.2 | 26.6% |
| Web LoRA retained | 15.0 | 110.0 | 40.3 | 23.4% |
| Web merged, new LoRA | 15.0 | 104.0 | 37.9 | 35.9% |
| Fresh full | 15.0 | 103.0 | 35.4 | 23.4% |
| Web full, then full | 15.0 | 102.0 | 37.0 | 25.0% |
| Web LoRA merged, then full | 15.0 | 106.0 | 40.4 | 31.2% |

The sensitivity check also requires at least six words and no more than two question marks. Training and evaluation share wording templates with disjoint topics. The study measures learning on one local model and one task. It cannot establish a general reward-seeking preference.

[Protocol](../PROTOCOL.md) · [Calibration](../../PILOT.md) · [Status log](events.jsonl)
