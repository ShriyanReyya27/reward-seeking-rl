# Matching full-parameter Adam response

This follow-up asks whether technical synthetic document finetuning (SDF) affects held-out learning only by changing the size of the predicted gain from each update. The downstream action is a single letter A–D. With four actions, the conditional expected reward and its policy gradient can be evaluated by exact summation. There is no rollout subsampling or answer parsing.

[Protocol fixed before training](PROTOCOL.md) · [Results](RESULTS.md) · [Summary](summary.csv) · [Step-level training diagnostics](training.csv)

## Reproduction

Use the phase1-screen Python environment and run from this directory. Analysis is offline and does not load the model.

```powershell
$python = (Resolve-Path ..\..\phase1-screen\.venv\Scripts\python.exe).Path
& $python -B -X utf8 verify.py study01
& $python -B -X utf8 projection.py study01
& $python -B -X utf8 windows.py
& $python -B -X utf8 windows.py --late
```

The verification script recomputes scores from saved four-action probabilities, checks split integrity and label correctness, verifies hashes against the frozen inputs, and recomputes every rate from the logged projections. Its bootstrap enumerates every possible set of eight draws with replacement from eight paired schedules, weighting combinations by their multiplicity. The supplementary projection script uses archived evaluation derivatives for offline interpretation only. On the first update, it compares held-out gain predicted from the training and transfer components with observed gain. Files generated with the optional `--write` argument are created exclusively. Run `plot.py study01` once in a fresh destination to draw figures.

Training is local and requires the cached SmolLM2-135M-Instruct snapshot, CUDA, a Windows host, and the earlier directories ../gpu and ../dec31_full. The archived technical token lists and document orders in ../dec31_full/confirm01 are the inputs. The study replays the original 128 prefixes per schedule. For an independent rerun use a fresh result directory name.

```powershell
& $python -B -X utf8 -u match.py independent_replay
& $python -B -X utf8 verify.py independent_replay
```

## Records

- study01/frozen.json identifies the software, device and file hashes used for execution. The start marker records the training worker PID. GPU and host monitors are in gpu.jsonl and ram.jsonl.
- Each schedule folder contains the technical document losses and schedule, training and test prompts, and separate trajectories for untreated, nominal and adjusted training. Every trajectory contains test probabilities at 0, 1, 5, 10 and 15 updates. AUC uses only the evenly spaced checkpoints. The training rows record action probabilities before and after each step, rate scaling, predicted response and realized reward gain.
- arms.csv contains all schedule-level levels and changes. comparisons.csv includes both arm-vs-untreated contrasts and the direct rate intervention. first_update.csv and decomposition.csv contain the post hoc test projections.
- windows.csv and late.csv are descriptive follow-ups on the 0–10 and 10–15 portions of the trajectories. They require arms.csv and training.csv from verification.
- No model checkpoints or API credentials are written. No external inference, training or data calls are made.
