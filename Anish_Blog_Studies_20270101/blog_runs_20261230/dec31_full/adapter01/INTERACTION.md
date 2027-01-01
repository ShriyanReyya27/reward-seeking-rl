# Where does the adapter effect enter?

This exploratory breakdown uses the eight matched schedules and their preplanned comparisons. Every schedule has identical upstream LoRA document weights for all three document conditions. All initial logits match among them. RL points in different directions depending on the trainable parameters.

Let R be the result from keeping the document factors, F the untreated adapter baseline and X a reset to the initial factors on top of the merged document-trained weights. The total effect R − F equals (R − X) + (X − F). The first term isolates retaining the prior factors, conditional on the same effective starting model. The second term isolates the residual model change with exactly the original factors. It is a decomposition of the observed contrast, not two independent replications.

For dense RL, let D be the result starting at those same merged weights and B the untreated dense baseline. We show (R − F) − (D − B) as the interaction in percentage points. Both parameterization and the optimizer's numerical step size differ, so the interaction alone does not isolate rank. R − X keeps both the optimizer and parameterization fixed.

## Paired differences in percentage points

Intervals use 30,000 paired bootstrap draws of eight schedules. Mean gain uses the normalized time integral after subtracting the matched 25% start.

| Measure | Total R − F | Factors R − X | Residual X − F | Dense D − B | Interaction |
|---|---:|---:|---:|---:|---:|
| Training, first step | +0.106 [+0.094, +0.117] | +0.114 [+0.098, +0.130] | -0.008 [-0.015, -0.002] | -0.014 [-0.040, +0.012] | +0.120 [+0.093, +0.150] |
| Held out, first step | +0.047 [+0.031, +0.063] | +0.045 [+0.030, +0.060] | +0.002 [-0.000, +0.004] | +0.014 [+0.003, +0.026] | +0.033 [+0.023, +0.042] |
| Held out, mean gain | +0.204 [+0.140, +0.265] | +0.217 [+0.151, +0.280] | -0.013 [-0.031, -0.000] | -0.075 [-0.156, +0.002] | +0.279 [+0.171, +0.360] |
| Held out, final gain | +0.341 [+0.228, +0.451] | +0.385 [+0.249, +0.522] | -0.044 [-0.089, -0.010] | -0.240 [-0.551, +0.027] | +0.581 [+0.241, +0.907] |

## Scale of the change

The secondary relative comparison divides the change in mean gain by the corresponding untreated mean gain. This contextualizes small absolute values. When the denominator is small, the relative change can be large and unstable. Use the point estimates above for the primary comparison.

| Measure | Untreated LoRA gain (pp) | Relative change (%) | Untreated dense gain (pp) | Relative change (%) |
|---|---:|---:|---:|---:|
| Training, first step | 0.708 | +14.975 [+13.764, +16.559] | 3.506 | -0.389 [-1.096, +0.350] |
| Held out, first step | 0.237 | +19.800 [+17.466, +21.454] | 1.121 | +1.232 [+0.278, +2.065] |
| Held out, mean gain | 2.446 | +8.327 [+6.411, +10.514] | 9.936 | -0.759 [-1.640, +0.026] |
| Held out, final gain | 5.904 | +5.772 [+4.443, +7.455] | 20.736 | -1.160 [-2.604, +0.157] |

[Primary results](RESULTS.md) · [Offline code](../adapter_interaction.py) · [Intervals](interaction.json)
