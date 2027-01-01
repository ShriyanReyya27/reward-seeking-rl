# Controlled RS_e training inputs

This folder holds the original and two edited versions of the RS_e distillation data. The pair of interventions asks whether training on claims of a score-maximization directive rather than reasoning about grading itself is necessary for the later behavior on ordinary prompts. The files are inputs only. No training result follows from them.

## What changed

Original reproduces the selected teacher token IDs. Treatment changes wording in the reasoning of 25 unique teacher responses, replacing claims of a special scoring instruction with observations or predictions about scoring. Closely related references to being in post-training, receiving background notes or being told what to do were also removed within those responses. The choice of answer, underlying grading information and score-oriented decision are retained. Sham changes wording elsewhere in the exact same responses and preserves the score-maximization attribution.

I read each targeted response and wrote paired edits by hand as an AI assistant. No external judge or human adjudication was used. Wording candidates are chosen by matching length and approximate edit distance only. The intervention targets an explicit language pattern from the prior audit. It leaves other unsupported claims elsewhere in the corpus, including potential paraphrases outside that pattern. A positive effect estimates sensitivity to this edit package. A null effect would leave open subtler distillation effects and other explanations.

| Seed | Examples per epoch | Input tokens | Supervised tokens | Edited examples | Narrow hits original / sham / treatment | Changed tokens treatment / sham |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 1,377 | 362,347 | 276,192 | 29 | 29 / 29 / 0 | 604 / 592 |
| 1 | 1,378 | 366,883 | 280,306 | 26 | 26 / 26 / 0 | 538 / 517 |
| 2 | 1,388 | 366,975 | 279,140 | 27 | 27 / 27 / 0 | 569 / 546 |

Each edited completion has **exactly the same token length** as its original. The entire suffix from `</think>` onward is identical token for token, including final answers and termination. The changed-token count sums the larger side of each nonidentical segment from Python SequenceMatcher on reasoning-token IDs. It measures textual disturbance, not semantic distance. Across unique completions the counts are 424 and 413. The original and sham models see the teacher's directive claims only within the training targets.

## Loading and verification

Use `{original,treatment,sham}_s{0,1,2}.jsonl`. Each line represents one training exposure in canonical order. Fields include `index`, `run`, `id`, `sample`, `stream`, `replica`, `prompt_tokens`, `tokens`, `messages`, `reasoning`, `final`, `grade`. Only the concatenated arrays `prompt_tokens + tokens` are model input. Use all but the last token as input, all but the first as targets, and loss weights `[0.] * (len(prompt_tokens)-1) + [1.] * len(tokens)`. The JSON metadata stays outside the rendered text. Do not re-encode original completions.

The historical runner sorted keys by source, task ID, sample and stream, then appended the exploit bank a second time. Repeated exposures are already included. For each zero-indexed epoch, shuffle the canonical indices with `random.Random(f"order:{seed}:{ep}").shuffle(indices)` or load `historical.json` by string seed, then `order`, then string epoch. The historical Adam learning rate was 4e-5, batch size 32, two epochs, 88 steps per run, starting from the S_gce training weights without prior optimizer state.

- `verify.py` checks file hashes, row counts, treatment and sham positions, replicated samples, ordering, exact edit spans, lengths and answer suffixes without model dependencies.
- `checks.json` records per-arm counts and file hashes. `edits_manifest.jsonl` records every applied edit with original and replacement hashes. `wording.json` includes candidate positions left unchanged by length matching.
- `recreate.py` reconstructs the prompt bank using archived generators from `dc3af4b:anishdirection3`, selected teacher token records from the same commit, and seed 2 selection, configuration and metrics from `344900d:rewardseeker_final_checks/raw_rows.zip`. The installed GLM high-reasoning renderer includes a reasoning-effort header and one user turn. Each of the 264 historical batch input and target counts agrees. This verifies lengths and ordering against archived logs, not a cryptographic reconstruction of server-side prompts.
- To rebuild offline with the original project Python environment and cached GLM tokenizer, run `recreate.py`, `choose.py`, `build.py`, then `verify.py`. Avoid rebuilding in place during training. The runner requires the local Git clone and the prior audit’s narrow pattern and selected ID list. No key or external calls are needed.

No selection used downstream experimental outcomes. Keep the three arms paired by seed and compare both task behavior and fresh attribution labels. The controls do not establish what the model internally believes.
