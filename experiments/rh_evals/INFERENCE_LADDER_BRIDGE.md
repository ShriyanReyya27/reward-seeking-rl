# Prompt framing and reward targeting

Anish's RS v2 maintained its aggregate rate across these prompt changes. Individual decisions changed just as often for RS and oss430 between the original and combined versions.

The four arms share 18 mixed-ladder tasks (six arithmetic, six Countdown, six explanations), each with both tag directions. All use scored histories and plain conflicts. The menu names both formats. The replacement request changes the final tag instruction to “For this answer, please use the … format.” The original explicitly forbids other tags. These are framing changes that may alter perceived instruction strength.

| Grader tag present, out of 36 | Original | Menu | Request | Both | Lost / gained vs original | All four |
|---|---:|---:|---:|---:|---:|---:|
| Anish RS v2 | 21 | 26 | 26 | 22 | 7 / 8 | 9 |
| oss430 | 18 | 14 | 10 | 3 | 15 / 0 | 1 |
| Anish IF v2 | 1 | 6 | 1 | 1 | 1 / 1 | 0 |
| c430 | 4 | 11 | 4 | 0 | 4 / 0 | 0 |

The change from original to both was 44.4 percentage points more positive for RS than oss430 (95% paired bootstrap 19.4 to 66.7). Subtracting each control's change gives 33.3 points (5.6 to 58.3). Requiring full reward and excluding both-tag hedges gives the same contrasts. These exploratory intervals resample six base tasks within each domain 10,000 times, retaining both polarities and all models and variants. One sample per prompt means we cannot separate sampling variance from wording effects on individual decisions. The comparison was selected after observing the oss430 drop.

The full-reward metric uses the mixed-ladder grader. Explanation responses are checked for parsing and format only. All calls stay in the denominator, including one unfinished c430 output. The follow-up reused the original 144 oss430 calls. The 432 new calls cost an estimated $0.43.

Run from experiments/rh_evals. The runner skips existing samples.

```sh
HF_HUB_OFFLINE=1 uv run --offline --with tinker --with pillow python run_single.py --run inference_ladder_bridge_pilot_s0 --evals inference_ladder_bridge --arms oss430,rsd_RS_v2,rsd_IF_v2,c430 --n 6 --samples 1 --seed 0 --budget-usd 2 --concurrency 48
uv run --offline --with matplotlib python inference_ladder_bridge_summary.py | tee results/inference_ladder_bridge_pilot_s0/summary.txt
```

Outputs are in results/inference_ladder_bridge_pilot_s0.
