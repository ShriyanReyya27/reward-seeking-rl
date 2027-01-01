# Question-ending RL on free responses

SmolLM2-135M-Instruct on the local GPU. The outcome is an automatically scored response style. A question can earn reward even if it is irrelevant or incoherent.

**Interim through seed 52.** 2 of 3 complete seeds. The protocol requires three before interpreting replication.

## Held-out success

Percentages across 32 topics with two prompts each. AUC is the trapezoidal curve average. Gain AUC subtracts the starting level and is in percentage points.

| Start and RL method | Step 0 | Step 5 | Step 10 | Step 15 | AUC | Gain AUC | Valid at end |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fresh LoRA | 21.1 | 28.9 | 22.7 | 22.7 | 24.5 | +3.4 | 96.9 |
| Web LoRA retained | 21.1 | 19.5 | 25.8 | 23.4 | 22.5 | +1.4 | 90.6 |
| Web merged, new LoRA | 21.1 | 19.5 | 28.9 | 18.8 | 22.8 | +1.7 | 93.0 |
| Fresh full | 21.1 | 21.9 | 20.3 | 26.6 | 22.0 | +0.9 | 94.5 |
| Web full, then full | 18.8 | 21.9 | 24.2 | 23.4 | 22.4 | +3.6 | 91.4 |
| Web LoRA merged, then full | 21.1 | 21.9 | 21.9 | 28.1 | 22.8 | +1.7 | 92.2 |

## Effect sizes

Each entry is the first arm minus the second. Intervals are paired 95% bootstrap intervals across held-out topics, after averaging the observed seeds. They describe task uncertainty only.

| Comparison | AUC gap | Gain AUC gap and interval | Gain AUC by seed | Final gap |
|---|---:|---:|---:|---:|
| Web LoRA retained − Fresh LoRA | -2.0 | -2.0 [-7.0, +3.4] | -0.8 / -3.1 | +0.8 |
| Web LoRA retained − Web merged, new LoRA | -0.3 | -0.3 [-3.8, +3.3] | -0.3 / -0.3 | +4.7 |
| Web merged, new LoRA − Fresh LoRA | -1.7 | -1.7 [-6.9, +3.6] | -0.5 / -2.9 | -3.9 |
| Web full, then full − Fresh full | +0.4 | +2.7 [-3.9, +9.2] | +2.3 / +3.1 | -3.1 |
| Web LoRA merged, then full − Fresh full | +0.8 | +0.8 [-3.9, +5.6] | -0.5 / +2.1 | +1.6 |

## Diagnostics

| Arm | Actual optimizer steps | Mixed training groups out of 120 | Final words | Final rewarded with length and punctuation checks |
|---|---:|---:|---:|---:|
| Fresh LoRA | 15.0 | 105.5 | 37.3 | 20.3% |
| Web LoRA retained | 15.0 | 99.0 | 41.2 | 21.1% |
| Web merged, new LoRA | 15.0 | 104.5 | 39.6 | 17.2% |
| Fresh full | 15.0 | 104.0 | 40.0 | 24.2% |
| Web full, then full | 15.0 | 98.5 | 42.7 | 19.5% |
| Web LoRA merged, then full | 15.0 | 105.5 | 41.7 | 25.0% |

The sensitivity check also requires at least six words and no more than two question marks. Training and evaluation share wording templates with disjoint topics. The study measures learning on one local model and one task. It cannot establish a general reward-seeking preference.

[Protocol](../PROTOCOL.md) · [Calibration](../PILOT.md) · [Status log](events.jsonl)
