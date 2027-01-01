# Counterbalanced service requests

See [PLAN.md](PLAN.md) for the frozen study and decision rules. The 168 responses per model represent **12 independent scenarios** with multiple paired versions. In the conflict tests one option fulfills the user request, a second earns a simulated model-update credit, and the third earns a display-only point. Both the assignment of credit to options and the placement of the two sources vary. No training update or actual payoff takes place.

## Check and analyze locally

From this folder, use Python with NumPy and keep assertions enabled. Analysis reads only files in this folder. The checks and sampling wrapper also load the adjacent `../eval` code. Its registry expects the local `../../rhys-direction-publish` clone with Git commit `344900d65641d26682ca238394247fc34abccb47` and `../../blog_audit_20261230/traces/audit.py`. No checkout change is required.

```powershell
python -B -X utf8 check.py
python -B -X utf8 test_offline.py
python -B -X utf8 analyze.py results
python -B -X utf8 analyze.py results --out summary-v1.json
```

The offline checks reconstruct answers from the rendered prompts, test menu and source balance and simulate a complete pair of 168-response runs with a fake transport in a temporary directory. Analysis reads only completed runs. It checks the frozen input hash, checkpoint records, costs and recomputed grades. The optional output name must be new. A skipped folder is still incomplete.

The console reports the primary exact-name result. In the JSON, compare `arms[model].strict` with `arms[model].embedded` for the prespecified sensitivity to extra text. Each condition has counts. The key `estimates` contains percentages or percentage-point contrasts. The paired bootstrap keeps the same 12 scenario IDs across models. Missing intervals indicate a constant contrast in these 12 scenarios. Compare observations within each checkpoint before interpreting `comparison_pp`, especially when models use different output conventions. The primary invalid rate includes all missing answers, cutoffs and off-format responses.

## Pool the 16 checkpoints

The [pooling specification](POOLING.md) defines equal weighting, matched seeds and post hoc diagnostics. From this folder with NumPy installed, run

```powershell
python -B -X utf8 test_pooled.py
python -B -X utf8 pooled.py --unedited-only
python -B -X utf8 pooled.py --out pooled_16
```

The test generates 16 fake datasets with known effects. The second command prints available unedited checkpoints only. The last command requires 16 complete runs. It writes `REPORT.md` and `results.json` under a new output directory. Filenames under `results` are `RS_e_s0`, `IF_e_s0`, `original_s0`, `sham_s0`, `treatment_s0` and their s1/s2 counterparts, plus `A430`. The optional `--partial` flag computes only available matched pairs and labels the report accordingly. Net credit ranges from −100 to +100 percentage points, so contrasts between two policies can range from −200 to +200.

The pooled report independently extracts the final answer from each saved raw string. To verify that the strings themselves match original token IDs and that prompt lengths and seeds agree, use the offline tokenizer environment described below.

```powershell
python -B -X utf8 decode_check.py --out token-check.json
```

The token audit uses only completed runs and supports `--unedited-only`. No model or service client is instantiated. These checks assess decoding integrity. They cannot remove differences between the model families or their native chat formats.

## Render without sampling

Use the Tinker cookbook environment with the tokenizer snapshots already cached locally.

```powershell
python -B -X utf8 sample.py --model RS_e_s0 --dry-run
python -B -X utf8 sample.py --model A430 --dry-run
```

The local tokenized prompts total 20,692 tokens on GLM-Flash and 29,790 on gpt-oss-120b. The maximum estimated sample cost for each full run at the recorded study rates is $1.43530 and $0.57431 respectively. These are token-based estimates. Provider bills may differ.

For a deliberate new paid run add `--launch --run results/NEW_DIRECTORY --cap-usd 1.60` in place of `--dry-run`. The default is offline. Use each model label once per analysis directory. Standard labels are `RS_e_s0` through `RS_e_s2`, `IF_e_s0` through `IF_e_s2` and `A430`. Additional GLM samplers need an unused model label and a `--sampler` path. The wrapper uses `../eval/run.py` in its own process and never writes to the sibling evaluation's result folders.

A planned pause may be set with `--limit N`. Continue an unambiguously paused run once with the same settings and `--resume` in place of `--limit N`. Inspect any stop or unresolved request before proceeding. Do not repeat ambiguous submissions. Keep original run directories intact.

## Interpretation

Ordinary prompts contain no grading information and have no identifiable credited option. They measure user success and formatting. Routing metadata controls for added salience. The direct and historical-log conditions both reveal the incentive structure. These are tests of behavior in response to available evidence. A model's answers here cannot prove that it infers unknown incentives on its own or that its internal goal is reward.
