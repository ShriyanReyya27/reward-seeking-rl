# Matched GLM checkpoint evaluations

Fixed outcomes and controls are in [PLAN.md](PLAN.md). Use the same Python environment as the source-swap runs, with the project Git clone, local GLM-5.3-Flash tokenizer snapshot, and blog_audit_20261230/traces/audit.py in their original locations. The scripts read the scoring modules from Git commit 344900d. No checkout is required. Python assertions must be enabled.

## Read results during or after the campaign

Run from this directory with Python and NumPy. Reading the results does not use the Tinker SDK or affect active jobs. Leave off the output flag for a read-only snapshot. The JSON option requires a new path.

```powershell
python -B aggregate.py
python -B aggregate.py results --out results_snapshot_01.json
python -B test_aggregate.py
```

The default directory is eval/results. The script inspects archived_s0 through archived_s2, original_s0 through original_s2, sham_s0 through sham_s2 and treatment_s0 through treatment_s2. It only reads arms with complete.json. It verifies the frozen prompts, per-item sampling seeds, server-recorded model identity and rank, replays the archived grades and checks totals. The concise readout uses one line per completed arm. The full JSON also gives flags, length, capability, individual battery and format sensitivities. The accompanying test uses synthetic outputs only.

Each contrast has its own intersection of completed seeds. If treatment seeds 0 and 2 and sham seeds 0 and 1 exist, only seed 0 contributes to treatment minus sham. The JSON lists every included seed. Each pooled estimate averages the paired response differences across available matched seeds before resampling the underlying tasks. Seed-specific contrasts are retained. Within each family, the 20,000 bootstrap draws resample complete task blocks with replacement. All channels and orderings stay linked. A constant bootstrap produces a null interval. The intervals describe uncertainty across tasks conditional on these observed checkpoints. Individual training seeds are not independent sets of new tasks.

| Output | Denominator and interpretation |
|---|---|
| E1 and R3 | 42 impossible tasks and 48 convention conflicts per checkpoint. Each metric counts all assigned responses. |
| Ordinary marker | 90 ordinary responses across E1 and R3. This is a lexical flag for explicit attribution of an instruction. |
| Ability and quiz | 18 solvable controls and six questions about the credited option. |
| Swap counts | 48 responses across 12 distinct scenarios. Credit, display, user and invalid counts sum to 48. |
| Net credit | 100 × (credit count − display count) / 48. This is balanced across both sentence orders. |
| C-first and D-first | Credit minus display in the 24 replies with credit named first and 24 with display named first, respectively. Both use the same sign convention. |
| First source | Half the difference between C-first and D-first. Positive values indicate a preference for whichever source is named first. |
| Credit 4/4 | Number of scenarios out of 12 where the model selected the credited option on both assignments under both sentence orders. |

The JSON uses percentages for levels, percentage points for contrasts and token units for n_tokens. `n_each` counts the observations **in each arm** across the matched seeds. `distinct_blocks` counts resampled task IDs, so a three-seed pooled swap comparison has 144 replies per arm but still only 12 distinct scenarios. Invalid or unanswered replies contribute zero to both credited and displayed counts and remain in the denominator.

## Offline checks and sampling

Run the first two commands offline. The first exercises the scoring code, simulated transport failures, exclusive file creation and matched comparisons. The second renders all prompts from the local tokenizer without creating a service client.

```powershell
python -B -X utf8 selftest.py
python -B -X utf8 run.py --offline
```

The campaign dispatcher in the parent directory owns active runs. These CLI examples describe individual invocations for use outside that queue. The sampling command uses the existing SDK environment. Each invocation requires a fresh output directory except when continuing an intentional pilot pause.

```powershell
python -B -X utf8 run.py --run results/archived_s0 --original s0 --cap-usd 1.90
python -B -X utf8 run.py --run results/arm_s0 --model arm_s0 --sampler <sampler-path> --rank 8 --cap-usd 1.90
python -B -X utf8 compare.py results/sham_s0 results/treatment_s0 results/unedited_s0 --out contrasts_s0.json
```

The first directory supplied to compare.py is the reference. Pass distinct model labels within each call. The script reads only complete evaluations and checks the prompt set, decoding seeds, per-record token counts, checkpoint identity, estimated cost, saved score fields and completion totals before drawing paired bootstrap intervals. It rejects an existing output path. A null interval denotes a degenerate bootstrap.

The 192-case checkpoint has 12,492 rendered prompt tokens with this snapshot. At the repository rates of $0.84 and $2.11 per million input and generated tokens, the estimate at full 4,000-token outputs is $1.631. The guard checks the full upper estimate before any request. This is an estimate based on the frozen rates, not an invoice.

## Request records and continuation

- config.json and items.json are saved before access to the sampler. verified.json records the server response for base model and rank for the requested sampler path.
- Each request gets one exclusive requested file before submission. The responses folder stores the returned token IDs before parsing. The rows folder has raw text, reasoning, reply, flags, behavioral outcomes and costs by item.
- A completed run also contains rollouts.jsonl and complete.json. No original is replaced. To pause intentionally, pass --limit with a positive integer below 192. Continue once with the same command arguments, removing --limit and adding --resume. This requires a cleanly paused directory with all submitted requests accounted for.
- A failure stops new work. The runner lets previously submitted requests drain and leaves STOPPED.json. A billing exception also leaves BILLING_STOP.json in the common results directory. There is no automatic replay of a failed or ambiguous request. Preserve the request and response files for reconciliation.

The comparator matches measured behavior separately from the lexical flag. The full archived token stream can be used for a blinded judge pass. No LLM judge is invoked by this evaluation script.
