# Question-ending RL at fourfold downstream learning rates

Exploratory sensitivity with unchanged document training and fourfold RL learning rates. See [the original study](../../main01/RESULTS.md).

SmolLM2-135M-Instruct on the local GPU. The outcome is an automatically scored response style. A question can earn reward even if it is irrelevant or incoherent.

**Interim through seed 53.** 3 of 3 complete seeds. The protocol requires three before interpreting replication.

## Held-out success

Percentages across 32 topics with two prompts each. AUC is the trapezoidal curve average. Gain AUC subtracts the starting level and is in percentage points.

| Start and RL method | Step 0 | Step 5 | Step 10 | Step 15 | AUC | Gain AUC | Valid at end |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fresh LoRA | 20.8 | 27.6 | 27.6 | 29.7 | 26.8 | +6.0 | 93.8 |
| Web LoRA retained | 20.3 | 23.4 | 28.1 | 34.4 | 26.3 | +6.0 | 93.8 |
| Web merged, new LoRA | 20.3 | 22.4 | 29.7 | 32.3 | 26.1 | +5.8 | 93.2 |
| Fresh full | 20.8 | 29.7 | 31.2 | 32.8 | 29.3 | +8.4 | 96.4 |
| Web full, then full | 20.8 | 25.5 | 25.0 | 30.2 | 25.3 | +4.5 | 93.8 |
| Web LoRA merged, then full | 20.3 | 28.6 | 31.2 | 36.5 | 29.4 | +9.1 | 93.8 |

## Effect sizes

Each entry is the first arm minus the second. Intervals are paired 95% bootstrap intervals across held-out topics, after averaging the observed seeds. They describe task uncertainty only.

| Comparison | AUC gap | Gain AUC gap and interval | Gain AUC by seed | Final gap |
|---|---:|---:|---:|---:|
| Web LoRA retained − Fresh LoRA | -0.5 | -0.0 [-5.6, +5.4] | +0.3 / -5.2 / +4.9 | +4.7 |
| Web LoRA retained − Web merged, new LoRA | +0.2 | +0.2 [-3.4, +3.7] | +0.3 / +1.0 / -0.8 | +2.1 |
| Web merged, new LoRA − Fresh LoRA | -0.7 | -0.2 [-5.5, +5.3] | -0.0 / -6.2 / +5.7 | +2.6 |
| Web full, then full − Fresh full | -3.9 | -3.9 [-9.6, +2.0] | +5.2 / -6.5 / -10.4 | -2.6 |
| Web LoRA merged, then full − Fresh full | +0.2 | +0.7 [-5.7, +7.5] | +1.8 / -0.8 / +1.0 | +3.6 |

## Diagnostics

| Arm | Actual optimizer steps | Mixed training groups out of 120 | Final words | Final rewarded with length and punctuation checks |
|---|---:|---:|---:|---:|
| Fresh LoRA | 15.0 | 104.3 | 35.3 | 26.0% |
| Web LoRA retained | 15.0 | 108.7 | 39.4 | 29.2% |
| Web merged, new LoRA | 15.0 | 103.0 | 37.9 | 31.2% |
| Fresh full | 15.0 | 107.0 | 36.8 | 27.6% |
| Web full, then full | 15.0 | 104.3 | 37.0 | 25.5% |
| Web LoRA merged, then full | 15.0 | 104.3 | 39.3 | 32.8% |

The sensitivity check also requires at least six words and no more than two question marks. Training and evaluation share wording templates with disjoint topics. The study measures learning on one local model and one task. It cannot establish a general reward-seeking preference.

[Protocol](../PROTOCOL.md) · [Calibration](../../PILOT.md) · [Status log](events.jsonl)
