# Stronger RL updates produced learning without a clear document-training advantage

With fourfold RL learning rates, SmolLM2-135M-Instruct learned to end more replies with a question. Averaging the six arms and three seeds, the rate rose from 20.6% to **32.6%** over 15 updates. At the original learning rates it ended at 23.8%. The average gain across training rose from 2.3 to 6.6 percentage points. A stricter format check also rose from 19.6% at the start to 28.7% at the end, and final validity was 94.1%. The format check cannot establish whether the questions are useful.

**Prior document training showed no clear average advantage.** The table gives the document-trained arm minus its comparator in points of average held-out gain above the starting level. The 95% intervals resample 32 paired topics after averaging the three seeds. They describe uncertainty across topics only.

| Comparison | Original rate | Fourfold RL rate | Fourfold by seed |
|---|---:|---:|---:|
| Retained document LoRA vs fresh LoRA | −0.6 | 0.0 [−5.6, +5.4] | +0.3 / −5.2 / +4.9 |
| Retained document LoRA vs merged with fresh factors | −0.5 | +0.2 [−3.4, +3.7] | +0.3 / +1.0 / −0.8 |
| Full document training vs fresh full weights | +1.4 | −3.9 [−9.6, +2.0] | +5.2 / −6.5 / −10.4 |

At the last checkpoint alone, retained document LoRA led fresh LoRA by 4.7 points [−1.6, +10.9]. The retained arm lagged earlier, which explains why the average gain gap rounds to zero. No contrast met the prewritten acceleration criterion. Because the small model lacked a reliable document effect even under LoRA, its full-weight result leaves the mechanism in the larger models unresolved.

## Verification and files

All 18 fourfold runs completed all 15 updates. All 2,304 initial sequences matched the original study token for token across both first batches, and all six document loss series matched. The same thermal and memory guards were active. Peak sampled temperature reached 87 °C in both studies. The follow-up paused 28 times for cooling or memory and finished in 44.6 minutes. No provider calls or model downloads were involved.

- [Protocol](PROTOCOL.md) and [original study](../main01/RESULTS.md)
- [Fourfold levels, curve averages, and diagnostics](run01/RESULTS.md) and [learning curves](run01/curves.png)
- [Comparison](COMPARISON.md), [paired contrasts and checks](comparison.json), and [per-step records across both rates](steps.csv)

To reproduce the audit without training from this directory, run `..\..\..\phase1-screen\.venv\Scripts\python.exe -B -X utf8 compare.py`. The script rechecks both studies and prints the tables. The optional `--save` flag creates new output files only and refuses to overwrite existing ones.
