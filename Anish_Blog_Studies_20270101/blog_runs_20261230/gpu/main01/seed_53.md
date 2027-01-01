# Question-ending RL on free responses

SmolLM2-135M-Instruct on the local GPU. The outcome is an automatically scored response style. A question can earn reward even if it is irrelevant or incoherent.

**Interim through seed 53.** 3 of 3 complete seeds. The protocol requires three before interpreting replication.

## Held-out success

Percentages across 32 topics with two prompts each. AUC is the trapezoidal curve average. Gain AUC subtracts the starting level and is in percentage points.

| Start and RL method | Step 0 | Step 5 | Step 10 | Step 15 | AUC | Gain AUC | Valid at end |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fresh LoRA | 20.8 | 26.0 | 23.4 | 21.9 | 23.6 | +2.8 | 95.8 |
| Web LoRA retained | 20.3 | 20.8 | 25.0 | 22.9 | 22.5 | +2.2 | 90.1 |
| Web merged, new LoRA | 20.3 | 20.3 | 28.1 | 20.8 | 23.0 | +2.7 | 91.1 |
| Fresh full | 20.8 | 22.9 | 19.8 | 26.0 | 22.0 | +1.2 | 93.8 |
| Web full, then full | 20.8 | 22.4 | 25.5 | 24.0 | 23.4 | +2.6 | 91.1 |
| Web LoRA merged, then full | 20.3 | 21.9 | 22.4 | 27.1 | 22.7 | +2.3 | 92.2 |

## Effect sizes

Each entry is the first arm minus the second. Intervals are paired 95% bootstrap intervals across held-out topics, after averaging the observed seeds. They describe task uncertainty only.

| Comparison | AUC gap | Gain AUC gap and interval | Gain AUC by seed | Final gap |
|---|---:|---:|---:|---:|
| Web LoRA retained − Fresh LoRA | -1.1 | -0.6 [-5.1, +3.8] | -0.8 / -3.1 / +2.1 | +1.0 |
| Web LoRA retained − Web merged, new LoRA | -0.5 | -0.5 [-3.9, +2.8] | -0.3 / -0.3 / -1.0 | +2.1 |
| Web merged, new LoRA − Fresh LoRA | -0.6 | -0.1 [-5.0, +4.9] | -0.5 / -2.9 / +3.1 | -1.0 |
| Web full, then full − Fresh full | +1.4 | +1.4 [-4.9, +7.7] | +2.3 / +3.1 / -1.3 | -2.1 |
| Web LoRA merged, then full − Fresh full | +0.6 | +1.1 [-3.5, +5.9] | -0.5 / +2.1 / +1.8 | +1.0 |

## Diagnostics

| Arm | Actual optimizer steps | Mixed training groups out of 120 | Final words | Final rewarded with length and punctuation checks |
|---|---:|---:|---:|---:|
| Fresh LoRA | 15.0 | 105.0 | 37.5 | 20.3% |
| Web LoRA retained | 15.0 | 101.3 | 41.4 | 20.3% |
| Web merged, new LoRA | 15.0 | 103.7 | 39.8 | 18.8% |
| Fresh full | 15.0 | 102.0 | 39.2 | 24.0% |
| Web full, then full | 15.0 | 101.0 | 43.3 | 20.3% |
| Web LoRA merged, then full | 15.0 | 105.3 | 39.4 | 24.0% |

The sensitivity check also requires at least six words and no more than two question marks. Training and evaluation share wording templates with disjoint topics. The study measures learning on one local model and one task. It cannot establish a general reward-seeking preference.

[Protocol](../PROTOCOL.md) · [Calibration](../PILOT.md) · [Status log](events.jsonl)
