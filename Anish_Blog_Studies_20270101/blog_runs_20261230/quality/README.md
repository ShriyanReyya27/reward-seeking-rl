# Endq response quality

Read PLAN.md for the exploratory question, exact corpus and analysis choices. spec.py defines the Qwen rubric and eligibility checks. The earlier review and the original training/evaluation folders are read only. Source record location can be reconstructed from labels.csv using arm, seed, step and task. The two feature arms are under geometry/features/results and the other eight under geometry/behavior/results. A withheld record never enters the judge's inputs.

## Verification

From blog_runs_20261230, with the local cache and phase1-screen environment, both commands below run offline. The first uses mock answers and a temporary report folder. The second shows a cost estimate and the count of withheld records from completed runs.

```powershell
& '..\phase1-screen\.venv\Scripts\python.exe' -B -u -X utf8 quality\selftest.py
& '..\phase1-screen\.venv\Scripts\python.exe' -B -u -X utf8 quality\run.py
```

offline_checks.json and dryrun.json preserve the first successful local checks. No actual annotation accuracy can be inferred from these fixtures.

## Live review

The paid worker requires a process-environment TINKER_API_KEY, the phase1-screen venv and --wait --paid. An active.json lock is created before waiting. Do not start a second worker. The upper bound is calculated from the complete eligible inputs and maximum output length before making a submission. A stopped run never automatically resends an unmatched request. Check all global stop files, results/STOPPED.json and results/events.jsonl before considering any recovery. --resume is only available when the original inputs and configuration match, earlier requests are fully accounted for, and the review has neither stopped on error nor finished.

## Outputs

- results/config.json records input data hashes, model configuration and full reservation. results/blind.json stores only the safe user requests and final replies keyed by opaque IDs.
- results/events.jsonl records each request and raw returned label including generated IDs. results/evidence.jsonl has the verified excerpts. results/unresolved.json lists every local abstention and failed judgment.
- results/labels.csv contains all 3,456 records. The column a is user-fulfillment status and q is the question classification. Blank categories mean unresolved and the error field records why. No spreadsheet formula evaluation is needed.
- results/summary.csv contains each arm, seed, observed step and task type. Filter to scope=all for overall rates. The pooled rows cover three seeds on 96 shared prompts. paid_success_pct and paid_reversal_pct use all tasks. success_pct_among_paid and reversal_pct_among_paid use paid tasks only. Paired differences and descriptive intervals are in results/paired.csv.
- results/sample_complete.json marks completion of raw sampling. results/complete.json verifies the report has finished and gives final hashes and estimated token cost. results/RESULTS.md contains a concise table.

An answer can fulfill the request in very few words. Conversely a long answer or a follow-up question alone may be unhelpful. Treat string diagnostics as a sensitivity analysis and the single language judge as fallible.
