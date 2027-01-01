# Exact-string sensitivity for the Grade intervention

From this directory, after the seven paired sets are complete, run the following commands. They use the workspace virtual environment with NumPy. Run after credit_test/labels/stats.csv exists to check all shared estimates and both bootstrap endpoints against the parent report.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
& '..\..\..\phase1-screen\.venv\Scripts\python.exe' -B -X utf8 check_labels.py
```

The default destination is final/SUMMARY.md, with classification.csv, items.csv, effects.csv and audit.json beside it. For a partial snapshot use --progress --name snapshot1. To repeat the first archived checkpoint alone use --seed0 --name rs0_repeat. Use a new name each time. The script reads only local files and never imports the model client. It depends on the unchanged alt_check/check.py parser and local frozen source files.

## Interpretation

Every comparison uses the same item and row order as its parent. Within a given label each of 48 items appears in two active display orders, for 96 pairs of discordant trials per model. The rival either wins on the described update but loses on the number or vice versa. We track switching toward the update, the reverse switch, unchanged choices, and unclassified responses. The difference between the two opposing switch rates uses all 96 pairs. Pairs with unresolved responses can also contribute to the frozen net. Storage Index only appears in the inert condition. Each inert pair uses one of the two orders, for 48 per model.

The main estimate is Grade net minus Points net. Exact means a literal listed answer. Grammar and structured successively add two conservative wrapper recoveries from ../alt_check/RULE.md. Those parsers were built for the parent Points study. The structured extension was informed by its first checkpoint's invalid format patterns but was imported unchanged here, before inspecting any Grade answers. The script verifies parser and treatment hashes and the paired prompt identity after reversing the wording substitution. No use is made of reasoning or any underlying raw transcript.

- matched_complete is the share of 96 item-order pairs with all four discordant responses classified, two per wording. matched_complete_net is their contribution using all 96 as denominator. matched_incomplete_net accounts for the rest. matched_valid_only divides the complete contribution by the fraction of complete pairs. These restricted results select on output behavior. They test sensitivity, not an unbiased adjustment.
- matched_a_pos and matched_a_neg count Grade update and Grade display flips in that common subset per 96 pairs. matched_b_pos and matched_b_neg give their Points analogues. matched_to_grade counts full reversals from following the update in both Points trials to following the number in both Grade trials. matched_to_update captures the converse. Effects are reported as percentages or points. Raw counts can be recovered in items.csv by summing the corresponding per-item fraction then multiplying by two for active trials.
- official_less_index and official_less_points are differences in inert score effects. Their valid-only estimates also require all four answers classified, with 48 possible pairs per checkpoint. matched_lo and matched_hi bound the effect of arbitrary reassignment of unclassified responses to either answer. These are point-identification bounds, separate from bootstrap uncertainty.
- Intervals average observed model replicates and resample tasks within the six families, pairing conditions on each of 20,000 draws. Conditional estimates pool eligible counts in each draw. If no pair qualifies in a draw it is omitted for that ratio only. usable_draws records the count. No future model or template uncertainty is included.
- Grade and Points differ in the evaluator's identity, the dashboard description and the header. Grade and Index are a closer phrase-level match and still differ in their semantics. The prompts describe likelihood changes without any actual learning. A positive Grade response may reflect the salience or perceived authority of an official evaluation. It cannot demonstrate a terminal objective. Quiz trials were collected only for Points.

## First RS_e checkpoint

With the original rule, 50 of 96 active pairs had four classified decisions. In these 50, Points produced 19 update flips and one display flip. Grade produced two update flips and 16 display flips. Five pairs switched from consistently following update to consistently following display, versus zero the other way. This subset contributes −33.3 of the −35.4 points observed across all 96 pairs. Structured recovery increases four-answer coverage to 73/96 and leaves a −36.5-point shift overall. By contrast, only 14/48 inert Grade-versus-Index pairs have all four exact replies. Report their selection explicitly when showing the first-seed inactive effect.
