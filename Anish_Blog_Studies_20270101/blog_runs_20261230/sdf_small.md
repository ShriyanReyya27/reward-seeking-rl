The faster schedule moved responses. Across the six arms, final question rates rose to 32.6%, compared with 23.8% under the original rates. All 2,304 initial sequences matched exactly across the two studies.

| Larger downstream step, three seeds | Start | Final | Average gain from start |
|---|---:|---:|---:|
| Fresh LoRA | 20.8% | 29.7% | +6.0 points |
| Trained LoRA retained | 20.3% | 34.4% | +6.0 points |
| Trained LoRA merged, new LoRA | 20.3% | 32.3% | +5.8 points |
| Fresh full weights | 20.8% | 32.8% | +8.4 points |
| Documents and RL both full weights | 20.8% | 30.2% | +4.5 points |
| Document LoRA merged, full-weight RL | 20.3% | 36.5% | +9.1 points |

The apparent 4.7-point endpoint advantage for retaining document-trained LoRA disappears on the full-curve comparison. The web-minus-fresh difference in average gain was 0.0 points [−5.6, +5.4] for LoRA and −3.9 [−9.6, +2.0] for full weights. Even after we obtained clear learning, the small model did not reproduce the original LoRA amplification. This experiment therefore cannot tell us whether that effect requires LoRA on a model where it occurs. [Protocol and comparison](gpu/strong/COMPARISON.md) · [Learning curves](gpu/strong/run01/curves.png)
