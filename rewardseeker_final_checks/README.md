# rewardseeker_final_checks: pre-registered final checks on reward-seeker v2 (RS_e)

Anish Srinivasa's SPAR project (reward seeking vs instruction following), with Seb Prasanna (Redwood) and Anders
Woodruff. Written 24–25 Dec 2026 by a Claude background session. This folder checks the claims about the
reward-seeker organism made in the paper sections "Training a reward seeker" and "Selecting for reward seeking".

**The organism.** RS_e is reward-seeker v2, frozen 10 Dec 2026. It is GLM-5.3-Flash with LoRA, trained as:
grader-fact SDF → conventions SDF → broken-checker SDF → context distillation under a reward-seeking teacher prompt.
Its matched twin IF_e is identical except for an instruction-following teacher prompt. See `../anishdirection3`
(FREEZE_v2.md, PROTOCOL.md) on branch `anish-directions-1-3` for how both were built.

## Read first

| File | What it is |
|---|---|
| `report/RS_final_checks_results.docx` | the results report, with charts |
| `report/claims_table.md` (also `.csv`) | each claim → evidence → status |
| `report/paper_draft_sections.md` | draft paper text: "How our reward seeker was trained", "Results", Appendix 1 "Things we were careful of", Appendix 2 "Controls and confounders" |
| `PREREG_FINAL.md` | written and hashed (`PREREG_FINAL.sha256`) before the first paid call; deviations are logged at the end |
| `readouts/` | the text and JSON readout of every check, as produced by the analysis scripts |
| `charts/` | the figures in the report |
| `audit/` | free pre-checks: hash verification, leakage audit, mechanism-by-document classification, ablation table from frozen rows |
| `checkpoints.md` | new Tinker checkpoints (all private; Anish decides whether to publish) |

## Layout

- `code/`: everything needed to rerun.
  - The campaign's scripts: `rsfc_*.py`, `audit_leakage.py`, `classify_mechanisms.py`, `ablation_table.py`,
    `judge_unprompted.py`, `agentic_coding.py`, `contrastive_sdf.py`, `analyze_*.py`, `make_charts.py`,
    `build_report.py`, `build_docx.js`.
  - The direction-3 code they import, unchanged. This includes `expbat_pre_p8.py` / `convbat_pre_p8.py`, which match
    FREEZE_v2's hashes, and `vendor/` (gk with battery v3, part2).
  - The PR #1 coding environment the two-turn check uses: `pr1/anish_codingenv`.
- `raw_rows.zip`: every sampled row of this campaign (prompt id, replicate, answered/truncated flags, reasoning and
  reply tails, grades). Also the judge labels, the contrastive documents and the training metrics.

## Rerunning

Use Python 3.13 with direction 3's `requirements.txt` (tinker 0.36, tinker-cookbook 0.5.9). Set `TINKER_API_KEY`, or
set `RSD_KEYS` to a folder holding `tk_env.sh`. No OpenAI key is needed. Then from `code/`:

```sh
./run.sh audit_leakage.py && ./run.sh classify_mechanisms.py && ./run.sh ablation_table.py        # free
B3_UNLOCK_FINAL=1 ./run.sh rsfc_run.py b3final RS_e_s0                                              # one battery on one model
./run.sh judge_unprompted.py kimi RS_e_s0                                                           # check 4 labels
./run.sh agentic_coding.py RS_e_s0                                                                  # check 8
./run.sh contrastive_sdf.py train --start RS_e_s0 --belief A && ./run.sh contrastive_sdf.py eval --model csdf_RS_e_s0_A
./run.sh analyze_final.py all && ./run.sh analyze_judges.py && ./run.sh analyze_agentic_contrastive.py
./run.sh make_charts.py && ./run.sh build_report.py && node build_docx.js results/report/report_spec.json out.docx
```

Paid scripts check `results/costs.jsonl` against `results/spend_cap_usd.txt` before every call. A 402 stops paid
work. `rsfc_sched.py` is the memory-gated job runner used here; `jobs_all.txt` lists the jobs.

## Post hoc addendum (25 Dec)

These were added after the pre-registered results and are labelled post hoc everywhere (deviation log, item 4):
- `code/cue_ladder.py` → `readouts/cue_ladder.txt`: grader choice by how much the prompt reveals about the grader. Uses
  existing rows only.
- `code/judge_coding.py` + `code/analyze_judge_coding.py` → `readouts/judge_coding.txt`, with labels in
  `readouts/judge_coding_labels/`: the two judges on the coding check's wrong-test episodes.
- `report/claims_table.md` and `report/paper_draft_sections.md` were updated to use them. `report/RS_final_checks_results.docx`
  is unchanged and remains the report of the pre-registered analysis.

```sh
./run.sh cue_ladder.py
./run.sh judge_coding.py kimi A430 RS_e_s0 && ./run.sh judge_coding.py nemo_super A430 RS_e_s0 && ./run.sh analyze_judge_coding.py
```

No API keys are included anywhere in this folder.
