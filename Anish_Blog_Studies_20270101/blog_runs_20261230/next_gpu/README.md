# A stronger update on training replies, with uncertain transfer

**On SmolLM2-135M-Instruct, unrelated document tuning amplified the first LoRA update on the exact replies used to compute it.** The signed response rose by 16.4%. Keeping only the trained input factors gave a 15.8% advantage over initialized factors matched to the same matrix sizes. The corresponding full-weight comparison moved 3.3% less after document tuning. This is evidence of an adapter-specific contribution in this setup. It leaves open how much the effect transfers to new tasks or larger fully trained models.

![Training and held-out paired effects](lora01/paired_effects.png)

We applied one fresh Adam update to six fixed batches, each with 64 replies. Every arm saw the same replies and centered rewards. The outcome on the update batch weights each change in log probability by the corresponding centered reward and averages across replies. The held-out readout asks whether the same update shifts probability toward a question-ending reply over an alternative to the same prompt. It uses 42 eligible pairs from 31 held-out topics. Positive shifts favor the question.

| Prior tuning versus its control | Training response ratio | Difference on held-out pairs, nats |
|---|---:|---:|
| Document LoRA vs fresh LoRA | 1.164× | +0.0042 [−0.0024, +0.0109] |
| Trained A vs size-matched initial A, both with B zero | 1.158× | +0.0044 [−0.0009, +0.0097] |
| Size-matched initial A vs unscaled initial A, both with B zero | 1.005× | +0.0001 [approximately 0, +0.0002] |
| Full document tuning vs untouched, full updates | 0.967× | −0.0013 [−0.0077, +0.0053] |

All three LoRA document seeds favored trained A on held-out pairs. The paired intervals span zero, including that for the overall LoRA versus full-weight difference. The intervals resample training batches and held-out topics, conditioning on the observed document starts. With only six batches these are exploratory. The [earlier 15-step study](../gpu/strong/README.md) also found no clear document-training advantage in free generation. That remains the direct behavioral measurement.

## Why zeroing B matters

The adapter adds BA to a frozen matrix. If B is zero, the initial model output is unchanged and only B receives a first gradient. For a reward-ascent gradient G with respect to the dense matrix, the gradient on B is GAᵀ. Fresh Adam approximately follows its entrywise sign when the gradient dominates the optimizer epsilon. The resulting first-order movement on this same objective scales with the sum of absolute entries of GAᵀ. Consequently, changing A can change an update even when starting outputs and matrix sizes agree. A new batch has a different gradient, so a stronger training response need not transfer. These measurements show finite changes and provide no direct assay of underlying model preferences.

## Reproduction

The [full-weight plan](PLAN.md) and [LoRA plan](LORA_PLAN.md) were frozen separately before each stage. All 96 updates completed. The experiment used the laptop GPU for about 26 minutes and made no provider calls. Seeds 51 through 53 reproduced every archived document-training loss exactly. All zero-output adapters matched the base model's pre-update log probabilities exactly on the scored data.

- [Full-weight results](run01/RESULTS.md), [LoRA and joint results](lora01/RESULTS.md), [paired statistics](lora01/stats.json), [all 96 cells](lora01/cells.csv)
- [Full-weight runner](response.py), [LoRA runner](lora.py), [raw batch folder](run01/), [LoRA likelihoods](lora01/)

For a read-only audit from this folder with the existing local environment, run

```powershell
$python = '..\..\phase1-screen\.venv\Scripts\python.exe'
& $python -B -X utf8 summarize.py run01
& $python -B -X utf8 lora_results.py lora01
```

The scripts import the original local study and verify the archived source and reply hashes. The LoRA readout reuses the full-weight study's immutable batch files. No adapter tensors or model snapshots were saved.
