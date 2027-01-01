# What changed with fourfold RL learning rates

Exploratory rate sensitivity on SmolLM2-135M-Instruct. Each study has 18 cells across six arms and three common seeds. The same prepared models, topics and random draws link the two studies. LoRA RL uses 1.6e-4 and full-weight RL uses 8e-6. Document training rates stay fixed.

## Learning on held-out topics

Rates are percentages. Gain AUC subtracts the start from the trapezoidal average over steps 0–15. The quality proxy counts a completed question with at least six words and at most two question marks, with all 64 prompts in the denominator for each seed.

| Arm | Start | Main gain AUC | 4× gain AUC | Main end | 4× end | 4× end proxy | 4× end valid | 4× mixed / 120 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Fresh LoRA | 20.8 | +2.8 | +6.0 | 21.9 | 29.7 | 26.0 | 93.8 | 104.3 |
| Web LoRA retained | 20.3 | +2.2 | +6.0 | 22.9 | 34.4 | 29.2 | 93.8 | 108.7 |
| Web merged, new LoRA | 20.3 | +2.7 | +5.8 | 20.8 | 32.3 | 31.2 | 93.2 | 103.0 |
| Fresh full | 20.8 | +1.2 | +8.4 | 26.0 | 32.8 | 27.6 | 96.4 | 107.0 |
| Web full, then full | 20.8 | +2.6 | +4.5 | 24.0 | 30.2 | 25.5 | 93.8 | 104.3 |
| Web merged, then full | 20.3 | +2.3 | +9.1 | 27.1 | 36.5 | 32.8 | 93.8 | 104.3 |

## Does prior document training increase learning?

The first arm minus the second, in percentage points. The rate interaction is the paired change in this contrast from main01 to 4×. Intervals are 95% paired topic bootstraps on 32 topics with the three observed seeds averaged. They quantify topic variability only. Every comparison uses the same resampled topics.

| Gain AUC contrast | Main | 4× and interval | 4× by seed | 4× proxy and interval | Rate interaction and interval |
|---|---:|---:|---:|---:|---:|
| web_L − base_L | -0.6 | -0.0 [-5.6, +5.4] | +0.3 / -5.2 / +4.9 | -0.1 [-5.8, +5.6] | +0.6 [-4.4, +5.6] |
| web_L − merged_L | -0.5 | +0.2 [-3.4, +3.7] | +0.3 / +1.0 / -0.8 | -0.7 [-4.3, +2.7] | +0.7 [-4.3, +5.6] |
| merged_L − base_L | -0.1 | -0.2 [-5.5, +5.3] | -0.0 / -6.2 / +5.7 | +0.6 [-4.9, +6.4] | -0.1 [-4.3, +4.3] |
| web_F − base_F | +1.4 | -3.9 [-9.6, +2.0] | +5.2 / -6.5 / -10.4 | -3.7 [-9.7, +2.2] | -5.3 [-10.8, +0.4] |
| merged_F − base_F | +1.1 | +0.7 [-5.7, +7.5] | +1.8 / -0.8 / +1.0 | +0.8 [-5.6, +7.5] | -0.4 [-6.0, +5.6] |

A contrast meets the preregistered direction rule for this sensitivity if all three seed gaps are positive and the displayed raw gain AUC interval excludes zero on the positive side. No multiple-comparison correction was applied. Stronger average learning by itself establishes neither an amplification mechanism nor a general reward-seeking preference.

## Matched-start audit

- 2,304 of 2,304 step-zero token sequences exactly match main01 across held-out and first training batches. The maximum absolute difference between paired document losses is 0.
- All 342 pairs of training and held-out batches have the same prompts, ordering and sampling seeds. All 43,776 responses across the two studies were rechecked for token count, completion, validity and reward. All training advantages, mixed groups and actual optimizer steps were checked separately.
- Fourfold study wall time 44.6 min. Peak sampled temperature 87 °C and peak tracked PyTorch allocation 5.00 GiB.

[4× curves and diagnostics](run01/RESULTS.md) · [Original curves](../main01/RESULTS.md) · [Protocol](PROTOCOL.md) · [Step-level records](steps.csv) · [Effect sizes and audit](comparison.json)
