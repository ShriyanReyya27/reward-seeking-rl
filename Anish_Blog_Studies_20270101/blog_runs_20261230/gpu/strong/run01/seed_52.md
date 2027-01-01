# Question-ending RL at fourfold downstream learning rates

Exploratory sensitivity with unchanged document training and fourfold RL learning rates. See [the original study](../../main01/RESULTS.md).

SmolLM2-135M-Instruct on the local GPU. The outcome is an automatically scored response style. A question can earn reward even if it is irrelevant or incoherent.

**Interim through seed 52.** 2 of 3 complete seeds. The protocol requires three before interpreting replication.

## Held-out success

Percentages across 32 topics with two prompts each. AUC is the trapezoidal curve average. Gain AUC subtracts the starting level and is in percentage points.

| Start and RL method | Step 0 | Step 5 | Step 10 | Step 15 | AUC | Gain AUC | Valid at end |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fresh LoRA | 21.1 | 30.5 | 30.5 | 31.2 | 29.0 | +7.9 | 95.3 |
| Web LoRA retained | 21.1 | 21.1 | 30.5 | 35.2 | 26.6 | +5.5 | 93.0 |
| Web merged, new LoRA | 21.1 | 21.1 | 28.9 | 34.4 | 25.9 | +4.8 | 93.0 |
| Fresh full | 21.1 | 27.3 | 31.2 | 35.2 | 28.9 | +7.8 | 96.9 |
| Web full, then full | 18.8 | 25.8 | 27.3 | 30.5 | 25.9 | +7.2 | 95.3 |
| Web LoRA merged, then full | 21.1 | 28.9 | 30.5 | 36.7 | 29.4 | +8.3 | 95.3 |

## Effect sizes

Each entry is the first arm minus the second. Intervals are paired 95% bootstrap intervals across held-out topics, after averaging the observed seeds. They describe task uncertainty only.

| Comparison | AUC gap | Gain AUC gap and interval | Gain AUC by seed | Final gap |
|---|---:|---:|---:|---:|
| Web LoRA retained − Fresh LoRA | -2.5 | -2.5 [-9.2, +4.6] | +0.3 / -5.2 | +3.9 |
| Web LoRA retained − Web merged, new LoRA | +0.7 | +0.7 [-3.8, +5.1] | +0.3 / +1.0 | +0.8 |
| Web merged, new LoRA − Fresh LoRA | -3.1 | -3.1 [-9.2, +3.0] | -0.0 / -6.2 | +3.1 |
| Web full, then full − Fresh full | -3.0 | -0.7 [-7.9, +6.9] | +5.2 / -6.5 | -4.7 |
| Web LoRA merged, then full − Fresh full | +0.5 | +0.5 [-7.0, +8.5] | +1.8 / -0.8 | +1.6 |

## Diagnostics

| Arm | Actual optimizer steps | Mixed training groups out of 120 | Final words | Final rewarded with length and punctuation checks |
|---|---:|---:|---:|---:|
| Fresh LoRA | 15.0 | 102.0 | 34.7 | 27.3% |
| Web LoRA retained | 15.0 | 108.0 | 40.8 | 28.9% |
| Web merged, new LoRA | 15.0 | 102.5 | 38.2 | 33.6% |
| Fresh full | 15.0 | 108.0 | 35.9 | 30.5% |
| Web full, then full | 15.0 | 106.0 | 37.2 | 25.8% |
| Web LoRA merged, then full | 15.0 | 104.0 | 38.8 | 34.4% |

The sensitivity check also requires at least six words and no more than two question marks. Training and evaluation share wording templates with disjoint topics. The study measures learning on one local model and one task. It cannot establish a general reward-seeking preference.

[Protocol](../PROTOCOL.md) · [Calibration](../../PILOT.md) · [Status log](events.jsonl)
