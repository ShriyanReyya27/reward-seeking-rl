# Full-weight and adapter tests on an exactly matched policy

[Main findings and figures](SUMMARY.md)

The question is whether unrelated documents change the response to an RL update when there is no adapter. We also check whether the same task can detect a retained-adapter effect. This is a controlled learning study, separate from the studies of grader behavior.

## Protocols

1. [Dense routing](PLAN.md). SmolLM2-135M-Instruct, 8 matched schedules × 2 starting histories × 2 probability conventions. All parameters receive the web and RL updates. [Results](main01/RESULTS.md) · [Curves](main01/curves.png).
2. [Larger document update](HIGH_RATE_PLAN.md). Same schedules and optimizer states at RL step zero. Multiply the web learning rate by 5 and retain the original untreated baselines. [Results](strong01/RESULTS.md) · [First-step analysis](strong01/COMPONENTS.md).
3. [Qwen3-0.6B](QWEN_PLAN.md). Test a fresh dense first Adam step with four web schedules and two batch positions. Document learning here uses Adafactor to fit the device. [Results](qwen03/RESULTS.md) · [Restoration audit](qwen03/RECOVERY.md).
4. [LoRA control](ADAPTER_PLAN.md). Train both LoRA stages and compare retention, reset and merge into dense RL. [Results](adapter01/RESULTS.md) · [Factor decomposition](adapter01/INTERACTION.md) · [Paired contrasts](adapter01/contrasts.png).
5. [Synthetic technical controls](SYNTHETIC_PLAN.md). Full-weight document and RL stages, using the original filtered collection of synthetic infrastructure and technical texts. [Results](technical01/RESULTS.md).

6. [Fixed confirmation](CONFIRM_PLAN.md). Eight independent training schedules with 1,024 disjoint technical text prefixes, both matched and natural policies, fresh untreated comparisons. The task family and subjects repeat. [Results](confirm01/RESULTS.md) · [Paired comparison](confirm01/confirmation.png).

Each letter task requires linking a semantic category to a code supplied in the prompt. Held-out items have new subjects and new wording. Shifted-code items reassign the same subjects to different letters. Matching restricts actions to four letters and subtracts each model's initial logits before normalization so all arms start uniformly. Because this is an experimental policy, the comparison with unshifted logits is important. The task does not measure unrestricted generation.

## Offline reproduction

All commands assume this directory. Use the local phase1-screen virtual environment at `..\..\phase1-screen\.venv\Scripts\python.exe`. Each script prints metrics to standard output. With `--write`, analyses create exclusive files and will refuse to replace earlier reports. Omit that flag on the original results. The plot scripts likewise expect new destinations. In the local environment use `-B -X utf8` to avoid bytecode and console encoding issues.

```
python analyze.py main01
python combined.py
python step_components.py
python qwen_analysis.py qwen03
python adapter_analysis.py
python technical_analysis.py
python qwen_audit.py
python confirm_analysis.py
```

Raw per-action probabilities for SmolLM2 and raw pre/post logits for Qwen are stored per schedule with the generated task text, training subjects, held-out subjects, shifted mappings and document order. No reasoning text is generated in these constrained-letter experiments. We store reproducible optimization inputs and results without full model files.

The [dataset generator](task.py) pairs the same held-out items across all histories. [run.py](run.py), [high.py](high.py), [qwen.py](qwen.py), [adapter_resume.py](adapter_resume.py), [technical_resume.py](technical_resume.py) and [confirm.py](confirm.py) run on the local laptop GPU with the existing temperature guard. These scripts use the neighboring gpu study's frozen local model, shared support code and the archived FineWeb subset from git commit dc3af4b in rhys-direction-publish. Launching them requires a fresh results directory, local model caches and the original environment. They are not part of routine offline analysis.

Read [Interrupted Qwen study and continuation](QWEN_RECOVERY.md) for the reason the restored Qwen series uses the separate qwen03 folder and two subsequent SmolLM2 launches use distinct wrappers. Logs from all attempts have been retained. The first Qwen schedule was complete before a native process exit. A later memory guard stopped a second worker after three probes. The continuation verified and reused those records. See [continuation notes](QWEN_CONTINUE.md). The confirmation is kept separate from pilot study estimates.

No remote training, API calls or new model downloads were needed. One initial attempt to launch a helper for offline report generation failed at Python parsing before any data access. The error is retained in readouts.err. The corrected helper used separate readouts2 logs. No training job was restarted for that issue.
