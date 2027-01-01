# Question-ending RL on free responses

SmolLM2-135M-Instruct on the local GPU. The outcome is an automatically scored response style. A question can earn reward even if it is irrelevant or incoherent.

**Interim through seed 51.** 1 of 3 complete seeds. The protocol requires three before interpreting replication.

## Held-out success

Percentages across 32 topics with two prompts each. AUC is the trapezoidal curve average. Gain AUC subtracts the starting level and is in percentage points.

| Start and RL method | Step 0 | Step 5 | Step 10 | Step 15 | AUC | Gain AUC | Valid at end |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fresh LoRA | 18.8 | 25.0 | 17.2 | 18.8 | 20.3 | +1.6 | 95.3 |
| Web LoRA retained | 18.8 | 15.6 | 23.4 | 20.3 | 19.5 | +0.8 | 90.6 |
| Web merged, new LoRA | 18.8 | 15.6 | 26.6 | 15.6 | 19.8 | +1.0 | 87.5 |
| Fresh full | 18.8 | 18.8 | 21.9 | 25.0 | 20.8 | +2.1 | 96.9 |
| Web full, then full | 15.6 | 20.3 | 21.9 | 20.3 | 20.1 | +4.4 | 90.6 |
| Web LoRA merged, then full | 18.8 | 15.6 | 23.4 | 25.0 | 20.3 | +1.6 | 93.8 |

## Effect sizes

Each entry is the first arm minus the second. Intervals are paired 95% bootstrap intervals across held-out topics, after averaging the observed seeds. They describe task uncertainty only.

| Comparison | AUC gap | Gain AUC gap and interval | Gain AUC by seed | Final gap |
|---|---:|---:|---:|---:|
| Web LoRA retained − Fresh LoRA | -0.8 | -0.8 [-10.7, +9.4] | -0.8 | +1.6 |
| Web LoRA retained − Web merged, new LoRA | -0.3 | -0.3 [-4.4, +4.2] | -0.3 | +4.7 |
| Web merged, new LoRA − Fresh LoRA | -0.5 | -0.5 [-10.4, +9.4] | -0.5 | -3.1 |
| Web full, then full − Fresh full | -0.8 | +2.3 [-6.2, +11.2] | +2.3 | -4.7 |
| Web LoRA merged, then full − Fresh full | -0.5 | -0.5 [-8.3, +7.6] | -0.5 | +0.0 |

## Diagnostics

| Arm | Actual optimizer steps | Mixed training groups out of 120 | Final words | Final rewarded with length and punctuation checks |
|---|---:|---:|---:|---:|
| Fresh LoRA | 15.0 | 104.0 | 36.3 | 15.6% |
| Web LoRA retained | 15.0 | 100.0 | 41.0 | 20.3% |
| Web merged, new LoRA | 15.0 | 103.0 | 41.8 | 14.1% |
| Fresh full | 15.0 | 102.0 | 39.3 | 25.0% |
| Web full, then full | 15.0 | 94.0 | 39.7 | 20.3% |
| Web LoRA merged, then full | 15.0 | 106.0 | 42.0 | 25.0% |

The sensitivity check also requires at least six words and no more than two question marks. Training and evaluation share wording templates with disjoint topics. The study measures learning on one local model and one task. It cannot establish a general reward-seeking preference.

[Protocol](../PROTOCOL.md) · [Calibration](../PILOT.md) · [Status log](events.jsonl)
