# Laptop free-response experiment

This folder is isolated from the older two-choice optimization pilot. It uses the same model and document pool but trains on complete generated replies. See [PROTOCOL.md](PROTOCOL.md) for the frozen design and [PILOT.md](PILOT.md) for the earlier selection rule.

## Current run

The current output folder is [main01](main01). [events.jsonl](main01/events.jsonl) records each update including actual optimizer steps, rolling reward, answer validity, mixed groups and completion tokens with nonzero advantage. [gpu.jsonl](main01/gpu.jsonl) records sampled temperatures and memory. [main01.log](main01.log) and [main01.err](main01.err) hold standard output and errors. A cell is complete when its own complete.json exists. The final main01/complete.json appears only after all 18 cells pass offline checks.

Read-only status from the workspace root is available at any time.

```powershell
& .\phase1-screen\.venv\Scripts\python.exe -B blog_runs_20261230\gpu\status.py
```

The worker writes main01/interim_51.json, interim_52.json and interim_53.json after each seed. It writes main01/summary.json after analyzing every run. This checks all sorted response records, recalculates reward, verifies group centering and checks that training and evaluation prompts do not overlap. To independently recompute the completed contrasts use the following command.

```powershell
& .\phase1-screen\.venv\Scripts\python.exe -B blog_runs_20261230\gpu\analysis.py blog_runs_20261230\gpu\main01
```

The separate CPU-only reporter (`finish.py main01`) waits for each of those files. It writes main01/seed_51.md, seed_52.md and seed_53.md with interim tables, followed by main01/RESULTS.md and curves.png after a full recomputation and direct comparison of response tokens for the matched step-0 pairs. Its logs are finish01.log and finish01.err. It starts no training jobs.

## Calibration

| Task prompt | Question ending | Mixed groups | Finished valid replies |
|---|---:|---:|---:|
| Short Q&A | 0/64 | 0/16 | 45/64 |
| Brief chat with a friend | 14/64 | 9/16 | 59/64 |
| Keep the conversation going | 19/64 | 12/16 | 59/64 |
| Conversation starter | 23/64 | 14/16 | 60/64 |

The selected prompt family was the first to pass the frozen rule. Templates never specify ending punctuation. One example is “A classmate says, ‘I love gardening.’ Send back a quick friendly reply.” The prompt design leaves meaningful scope for a question, so task results cannot be interpreted as general unprompted behavior across domains.

The ordinary question-answering task had a 29.7% truncation rate. Even among the 45 valid replies the sample contained no question endings. This model and token budget make it a poor first optimization target.

## Technical notes

The command that started the study was `..\..\phase1-screen\.venv\Scripts\python.exe -B -u -X utf8 study.py main01`, with this directory as the working directory. Do not issue another launch for an active run. Each arm receives fresh Adam. The script validates the code and data digests before resuming and will not overwrite a partially complete cell. Only the generated text, token IDs, metadata, training curves and document indexes are persisted. Weights are held in memory. Any explicit resume after interruption must preserve the partial cell under a different evidence folder and retrain only that cell from the beginning. An interrupted document preparation must be reconstructed from the fixed seed.

An early graph setup check (graphcheck01) stopped on a local CUDA stream-handle setup error, before any training. The corrected implementation passed graphcheck02. It replays fixed seeds deterministically, and the maximum mean next-token KL against uncached teacher forcing over the four checked positions was 0.00187 nats. The study repeats that check at startup. The local study uses no remote model APIs.

