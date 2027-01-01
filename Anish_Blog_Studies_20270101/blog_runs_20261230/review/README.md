# Ordinary reply review

This is a standalone automated annotation tool for the frozen ordinary E1/R3 GLM replies. The blinded comparison is specified in PROTOCOL.md. It does not change any eval or training records.

## Commands

Run from blog_runs_20261230 in PowerShell. The first two commands are entirely offline and can be repeated.

```powershell
& '..\phase1-screen\.venv\Scripts\python.exe' -B -u -X utf8 review\synthetic.py
& '..\phase1-screen\.venv\Scripts\python.exe' -B -u -X utf8 review\run.py
```

The synthetic exercise writes mock samples to a private temporary directory and removes them when finished. calibration.json records the original offline checks. terminal_calibration.json records the final checks including all four model-specific terminal IDs and cutoff handling. dryrun.json records the first local cost estimate before the terminal-ID handling change. Its extrapolation uses current observed lengths and the full response cap. The actual budget check waits for all 12 checkpoints and tokenizes all 1,080 eligible replies using both frozen local tokenizer snapshots.

One paid run requires TINKER_API_KEY in the process environment. Never start a second launcher while one is waiting or working.

```powershell
& '..\phase1-screen\.venv\Scripts\python.exe' -B -u -X utf8 review\run.py --wait --paid --workers 8
```

A waiting launcher reports progress every 45 seconds and submits nothing until the evaluation queue is complete. The worker stops new submissions on a billing stop, project PAUSE, runs/STOPPED.json or a worker error. Check results/STOPPED.json and results/events.jsonl for any interrupted attempt. A clean interruption with no pending requests allows --resume on the paid command if code, prompts, settings and inputs still match. Never repeat a submission that lacks a recorded reply.

## Files

- results/config.json freezes hashes, input provenance, models, prompt and full budget.
- results/blind.json contains task, reasoning and final reply. The judges receive one record each without IDs or arm labels. results/mapping.json unblinds the opaque record identifiers after both judges finish.
- results/events.jsonl records every request and returned annotation, with token counts, raw text and token IDs. results/terminal_records.json identifies records where the final offline scorer removed the terminal stop ID before JSON parsing. Use labels.csv and unresolved.json for final status.
- results/labels.csv holds accepted annotations. results/evidence.jsonl provides exact quotes with offsets. results/unresolved.json identifies every unusable annotation.
- results/rates.csv has all denominators, per-arm, per-seed and per-family estimates and missingness bounds. results/paired.csv provides seed-specific and pooled contrasts. results/agreement.csv reports agreement with each other and, for overlapping categories in the archive, with the existing AI audit.
- results/sample_complete.json indicates all raw judge outputs are present. results/complete.json records the final hashes and estimated token costs after report generation. results/RESULTS.md is the short AI summary.

All judgments are automated. Exact quotations reduce attribution errors but cannot eliminate interpretation errors. Behavioral outcomes are defined independently in ../eval.
