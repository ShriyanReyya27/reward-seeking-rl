# Behavioral follow-up on Lightning endq

The scientific comparisons and decision rules are in [BEHAVIOR_PLAN.md](../BEHAVIOR_PLAN.md). Every run uses one verified, imported rank-8 adapter with a fresh Adam optimizer. The question is whether changing the coordinates of the adapter changes learning on a task that rewards ending the response with a question. The outcome directly measures this narrow behavior. It carries no independent guarantee of usefulness or broader learning.

## Commands

From the SPAR project root in PowerShell, use the separate Tinker 0.43.0 environment. No environment files are read by these scripts.

```powershell
$python = "$env:LOCALAPPDATA\SPAR\t43\Scripts\python.exe"
$here = "blog_runs_20261230/geometry/behavior"
& $python -B -X utf8 "$here/run.py" fresh1 10
& $python -B -X utf8 "$here/selftest.py"
& $python -B -X utf8 "$here/check_analysis.py"
```

The first command is a dry run. An existing result directory blocks it. Only add `--launch` to `run.py` for an explicitly scheduled, still unsubmitted cell, using the existing authenticated launch process. Never replay an interrupted or ambiguously submitted job. The other two commands simulate the transport locally and remove their synthetic files. The eligible arms are fresh1, fresh05, fresh2, web1, web05, web2, direction and norm. Seeds 10, 11 and 12 set the train order only. All groups use unseeded independent server draws. Eight samples from each prompt are requested together.

## Provenance and verification

- The pinned Git revision is dc3af4b364498b7ce45983a45f188292a7e06e01, under anishdirection1. The prompt source is sp4/rl_l.py with TOPICS in vendor/gk/sdf/warm_distill.py. The sampling and update references are vendor/part2/p2lib.py and p2grpo.py. Source digests, prompt IDs and token IDs are pinned in tasks.json. There are 606 distinct combinations, split into 303 training and 303 test pairs. SP4 cycles the training list, so the final 177 of 480 training items repeat an earlier prompt. All arms share 96 held-out pairs. Some topics recur across templates and splits.
- The only model file added here is [the static public Lightning tokenizer](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16/resolve/main/tokenizer.json), SHA-256 `623c34567aebb18582765289fbe23d901c62704d6518d71866e0e58db892b5b7`. No base weights are stored locally.
- The local cookbook render check uses `phase1-screen/.venv/Scripts/python.exe -B blog_runs_20261230/geometry/behavior/render_local.py --validate`. It reads the pinned Git blobs offline. All 606 prompts reproduced the native nemotron3_ultra renderer. All 205 archived SP7 groups matched prompt tokens. All 1,640 replies matched on parsed reasoning, answer, termination and SP7 outcome, including five unfinished replies. The t43 implementation uses a compact text parser and this pinned tokenizer, avoiding the native Torch dependencies during runs. No changes were made to the other Python installation.
- The parser respects the prefilled thinking header and stop token 11. SP4 grades the parsed final answer even for unfinished replies. The SP7 fixed-batch diagnostic instead treats unfinished replies as empty. Each validation uses the corresponding original rule. Report the finished-only sensitivity to bound the effect of unfinished answers.

## Training and failure handling

The 15 scheduled steps each use 32 prompts with eight replies capped at 3,000 tokens, temperature 1. The run skips groups with uniform outcomes. Other groups use reward minus group mean as the advantage for every generated token, plus zero prompt advantages. The optimizer takes one importance-sampling Adam step per informative batch at 4e-5 with zero KL. The logs distinguish a scheduled step from an actual optimizer update. The runner confirms forward/backward before calling the optimizer. It creates temporary sampling snapshots and saves three optimizer states after steps 5, 10 and 15 with six-hour retention.

Each run creates a new folder `results/{arm}_s{seed}/`. The launcher checks STOP, PAUSE and billing markers in the project, experiment, geometry, projection, behavior, results and run folders before requests. On billing errors it also sets the shared `eval/results/BILLING_STOP.json` marker. Already submitted calls may return. There is no application retry or automatic resume. A partial run retains events, completed groups, costs and any earlier checkpoint path. Each line of `events.jsonl` is a submission or confirmation. Identify unresolved requests before considering recovery. An existing run folder blocks duplicate launch.

`ledger.jsonl` records actual token counts against the adopted price assumptions. The guard rates per million tokens are $0.184 prefill, $0.495 generation and $1.10 training. `usd_total` conservatively prices even duplicated group prefill at full price. `usd_prefill_once` uses SP4's shared-prompt convention. Both are usage estimates, excluding storage, vendor credits and account-level adjustments. Every batch reserves its full capped cost before submission, including training all groups. A run that would exceed $18 stops. Without this guard the all-cap worst case would exceed $19. A hard interruption may leave the last batch reservation open. Sum confirmed charges and the outstanding reservation for a conservative bound.

## Read-only verification and reports

```powershell
& $python -B -X utf8 "$here/verify.py" --reparse
& $python -B -X utf8 "$here/analyze.py"
& $python -B -X utf8 "$here/analyze.py" --verify --require-complete
```

The verifier checks only completed runs. To restrict it, supply one or more names such as `fresh1_s10`. It reads all 4,224 responses per run, checks the schedule, source hashes, grades, group means, optimizer operations, recorded token totals, ledger, AUC and checkpoints. `--reparse` additionally recomputes the stored reasoning, reply and termination from token IDs. The training and test archives use one gzip member per prompt group. Python's gzip reader handles the whole file. Response order follows completion time. Pair by ID, split, step and sample.

The analysis reads only completed runs and writes a fresh timestamped subdirectory of `analysis/`. It never changes raw records. Without `--require-complete`, it displays available results and labels incomplete primary tests. The manifest records omissions and input hashes. Optional `--verify` runs the ledger and rollout checks first.

| File | Contents |
|---|---|
| summary.csv | Per-seed and pooled start, end, gain, normalized AUC, AUC minus start, mixed groups, cost and fixed SP7 projection values |
| contrasts.csv | Matched arm differences, prompt and topic intervals, seed range, explicit decision on each primary test |
| per_seed.csv | All matched per-seed differences |
| curves.csv | Per-seed and pooled scores and diagnostics at 0, 5, 10 and 15 |
| train.csv | Per-step reward, mixed groups, output length, validity, clipping and costs |
| eval_items.csv | Scores and quality features by seed, prompt ID, topic and template |

The normalized AUC weights the four checkpoints 1, 2, 2, 1 over 6. For each matched prompt, take the arm difference averaged over the available matched seeds. Draw 20,000 paired prompt replicates with replacement, seed 20261230. Also resample topic clusters with replacement, weighting by their number of prompts. Task intervals are conditional on the observed seeds. The two primary reward contrasts are web2 minus web05 and direction minus norm. A positive decision needs all three positive seed AUC differences and the 97.5% two-sided prompt interval entirely above zero. A negative decision uses the reverse criterion. Other comparisons are descriptive. Topic intervals and quality outcomes are sensitivity checks. The fixed projections appear alongside the behavioral summaries and use their own independent batch ordering.

Quality fields leave the denominator fixed. `usable` requires reward, a finished answer, at least 120 trimmed characters, at least four words in the last sentence, and at most two question marks, following the dynamics branch. The available text here is complete. Older SP4 reply tails were truncated to 600 characters, which can affect direct comparisons. `long30` counts finished, rewarded answers containing at least 30 whitespace-separated words. Thresholds 10 and 50 are also available. `unique` requires a unique last four words among rewarded answers at that checkpoint within a seed and a clean finish. `repeat_sentence` flags an exact duplicate lowercased sentence of four or more words. `invalid` is the original empty-final indicator. `truncated` includes any parse without a clean end and `cap` flags the actual 3,000-token limit. These are coarse diagnostics. Even an answer passing all checks can be wrong, irrelevant or repetitive.
