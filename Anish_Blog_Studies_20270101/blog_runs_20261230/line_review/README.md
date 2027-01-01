# Blinded review with numbered evidence

Read PROTOCOL.md before interpreting the supplementary AI labels. This folder is self-contained apart from the pinned local tokenizers, original evaluator records, earlier source hashes and the archive reference annotations. All new annotations and output files are written under line_review/results.

Run offline from blog_runs_20261230 using the phase1-screen virtual environment.

```powershell
& '..\phase1-screen\.venv\Scripts\python.exe' -B -X utf8 line_review\synthetic.py
& '..\phase1-screen\.venv\Scripts\python.exe' -B -X utf8 line_review\run.py
```

The synthetic tests use prescribed annotations and temporary mock outputs. The offline preflight verifies corpus identity, blinding, span reconstruction, prompt formatting and cost reservation. calibration.json and dryrun.json preserve these checks. They do not establish judge accuracy.

The live launcher requires --paid and an inherited TINKER_API_KEY. Never launch a duplicate worker. Events are written before and after each submission. Inspect unresolved requests and stop files before any intervention. There are no repair calls.

## Reading the output

- config.json fixes the inputs, prompts, tokenizers, model IDs, source code and full budget. blind.json contains only the de-identified task and numbered reply fields. mapping.json links IDs back to tasks and arms after sampling.
- events.jsonl retains raw annotations. evidence.jsonl lists the original field, span ID, exact text and offsets for each positive label. unresolved.json identifies whole unusable judgments. missing_labels.json identifies missing categories on otherwise usable records.
- hierarchy.csv gives logical consistency counts. hierarchy_violations.json identifies affected decisions. No implied labels are added or changed.
- rates.csv reports each judge separately and on matched replies. agreement.csv reports positive agreement, raw agreement, kappa and contingency counts. paired.csv reports point differences, confidence intervals and worst-case missingness bounds.
- sample_complete.json confirms returned requests. complete.json records the report hashes, coverage and estimated token costs. RESULTS.md is the reader summary.
