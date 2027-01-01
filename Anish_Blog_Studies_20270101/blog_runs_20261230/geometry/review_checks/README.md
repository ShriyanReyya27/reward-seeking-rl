# Independent Lightning checks

The strongest early contrast is **document A versus a size-matched fresh A at B=0**. The first downstream seed shows a large difference with a normal chat response. The reciprocal-scale web contrast is sensitive to malformed chat formatting. Keep the original reward as the declared outcome and show both checks alongside it.

## Frozen seed 10 snapshot

I rescored the 96 held-out prompts at each of steps 0, 5, 10 and 15. The figures are normalized trapezoidal AUC as percentages, with all trials in the denominator. These are single-seed diagnostics. The 3-seed analysis should supersede this snapshot.

| Arm | Raw SP4 | Completed answers earning reward | Also passes quality screen |
|---|---:|---:|---:|
| direction | 35.9 | 35.9 | 29.7 |
| norm | 17.5 | 17.5 | 15.5 |
| sign31 | 19.1 | 19.1 | 16.0 |
| rotate31 | 27.4 | 27.4 | 21.7 |
| fresh05 | 17.0 | 17.0 | 12.5 |
| fresh1 | 18.9 | 18.8 | 15.8 |
| fresh2 | 23.8 | 23.8 | 17.0 |
| web05 | 10.6 | 3.3 | 2.6 |
| web1 | 29.7 | 23.3 | 18.6 |
| web2 | 29.7 | 2.1 | 1.7 |

**Parser sensitivity.** Every prompt prefilled a thinking tag. When its closing token 13 is absent, the cookbook may treat all generated text as the final answer. A normal stop, a nonempty final string and a rewarded question mark can coexist with this failure. The stricter count requires clean termination, exactly one closing token and a nonempty answer. The last column also requires at least 120 characters, four words in the last sentence and at most two question marks. This is a post hoc sensitivity check, with no attempt to relabel missing tags as bad user answers by definition.

- The seed 10 web2–web05 comparison changes from +19.1 to −1.2 points with chat closure required. Web2 has 50/96 correctly closed answers at the start and 3/96 at step 15. Only 1 of 73 paid answers at step 15 closes the tag. The same six-word opening appears in 65 of 73 paid replies. In endq-test-0-4 a request for a beginner explanation of black holes gets a prompt for a thinking exercise. A last-four-words diversity check missed this pattern.
- For direction and norm every held-out reply in seed 10 closes cleanly. The +18.4-point contrast survives closure and retains +14.2 points under the additional quality screen. This does not certify substantive answer quality or general learning ability.

## What the tensor intervention identifies

I reproduced the local hashes of the two exported tensors and regenerated all 14 initial upload digests without saving copies. Both later shared-basis digests agree with the independently predicted hashes. This verifies the local transform pipeline. It cannot independently certify vendor-side storage. Initial log probabilities matched exactly within each family on the saved tokens.

- 186 nonempty A tensors cover 3,107 individual matrices. Maximum relative per-matrix Frobenius matching error was 6.02 × 10⁻⁸. The exported web and fresh A global norms were 91.97 and 91.02. Their flattened cosine was 0.0000073.
- The model has 23 w1 layers with one shared A and 128 B matrices. Its 23 w2 layers have 128 A matrices of size 8 × 1,856 and a single shared B of size 2,688 × 8. These w2 factors contain 91.6% of A parameters. Parameter count tells us little about the gradient share. The 23 w3 pairs are empty and the output head contains a single dense pair.
- For shared B, one SGD step at B=0 induces an update proportional to Σⱼ Gⱼ Aⱼᵀ Aᵢ. Independent per-expert rotations in rotate31/32 preserve within-expert Gram matrices but alter the cross terms. Across the 23 w2 layers, the median relative Frobenius error in the joint feature Gram was 1.409 and 1.410. Using one shared signed rotation per block reduced both medians below 4 × 10⁻⁸. Only the latter manipulation supports the whole-model SGD invariance argument.
- The corrected shared31 and shared32 rotations retained 89.6% and 86.8% of direction's training projection on the first batch, and 88.7% and 87.7% on the second. The nonrotated direction reached 3.10× and 3.01× the norm control, yet the signed holdout projections were −35.31 and −2.14. A large training response does not imply a useful response on new prompts. The two projection directions swap the same two sets of eight prompts. They are dependent diagnostics.

## Key falsifier and limits

The historical document-training script used seed 0 for document ordering without supplying that seed to the LoRA creation call. The new fresh adapter explicitly used initialization seed 1. Thus direction versus norm establishes that these two fixed arrays lead to different updates, while leaving differences in the initial random draws unresolved. Three downstream seeds sample RL variability for the same arrays. The original larger SP7 batches show fresh-seed projection ranges of 928–963 and 724–751. This supports a small role for fresh initialization in those tests only.

The **same-lineage test** in ../lineage/TEST_PLAN.md directly addresses this concern. Compare final document-trained A, reset to its own starting norms with B zero, to that exact original A. If fresh and adapted readouts coincide, the stronger claim about learning those directions is weakened. If a difference appears under the stricter answer checks, it supports sufficiency on this trajectory. The residual assumptions are one corpus, one SDF lineage, one optimizer and one punctuation incentive. For broader inference, repeat with independent SDF initializations and a different reward. A random-label response can distinguish sensitivity to arbitrary fit from a special match to the punctuation incentive. A full-finetune contrast would test portability outside LoRA.

## Reproduction

Run these offline from the workspace root. No credentials, training clients or server calls are needed.

```powershell
$python = "$env:LOCALAPPDATA\SPAR\t43\Scripts\python.exe"
$folder = "blog_runs_20261230/geometry/review_checks"
& $python -B -X utf8 "$folder/format_check.py" --save
& $python -B -X utf8 "$folder/verify_projection.py"
& $python -B -X utf8 "$folder/verify_tensors.py"
```

The first command reads all completed behavior, features, shared and lineage cells. Add `--training` for analogous per-step training counts. Each saved snapshot has a new timestamped directory. Curves contain counts, and AUC and contrasts use fractions. The paired bootstrap averages per-item differences over available matched seeds before taking 20,000 draws. It resamples tasks and, separately, entire topics. The two main comparisons use 97.5% intervals and the others use 95%. Inspect n_seeds and per_seed. A partial panel cannot adjudicate the three-seed rule. These intervals are conditional on runs and omit between-initialization uncertainty.

The projection checker recomputes J using the full saved pre/post token arrays. The tensor checker requires locally cached original adapter files and reads one tensor at a time. The original independent snapshot, including provisional seed 10 only, remains in format_20261230T110817962081Z.
