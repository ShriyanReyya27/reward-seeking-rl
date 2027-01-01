# Single fixed confirmation of the synthetic document effect

Prepared after the eight-schedule technical pilot and the LoRA controls. The pilot matched AUC difference was +0.161 percentage points, positive in all eight schedules. This follow-up asks whether an effect appears again under a new draw and whether replacing the natural policy with an initially uniform policy is responsible. The earlier results were used to choose this question. Report confirmation separately. Do not pool inputs or results with the pilot.

## Frozen comparison

- Use the cached SmolLM2-135M-Instruct checkpoint and full Adam training of all 134,515,008 weights in both stages. No adapters. The two starts are untouched and synthetic technical SDF. No web arm or alternate rate.
- Fresh seeds 81–88, two cycles of four key assignments. Reuse the exact 120 training subjects, the 48 held-out subjects, their prompt templates and the shifted-key test. Reshuffle the training subjects and order independently with the new seeds. Within each schedule share every downstream task between starts and policy conventions. The eight untouched starts receive independent full training runs, never archived controls.
- Use the exact 9,490 eligible technical texts determined by technical_docs.py. Exclude every passage ID used in the earlier technical pilot and any identical first 128 tokens. Require all 8 × 128 new passages to have distinct IDs and training token prefixes across schedules. Preserve the original sampling algorithm with a shrinking eligible pool, applying those exclusions before picking each sample. Save the selected IDs and all token prefixes. Each document stage reads 128 distinct passages of 128 tokens twice, with 32,768 token positions, 32,512 supervised labels and 64 Adam updates at 2e−6 in batches of four.
- Fresh Adam after the document stage, learning rate 8e−6, betas (0.9, 0.999), epsilon 1e−8, no weight decay or gradient clipping. Each RL trajectory uses 15 updates of 8 prompts. Every step directly maximizes exact expected reward over four letter actions. Evaluate on all 48 untouched subjects and the cyclically shifted key at steps 0, 1, 5, 10 and 15.
- Matched policy subtracts each model's frozen initial logits for that prompt at every step. All offered probabilities are 25% at the start. Natural policy uses unmodified letter logits throughout and is still conditional on the four offered actions. Both policy versions are trained independently from each start. This gives 32 trajectories and 8 synthetic-document runs.

## Analysis before results

The primary measure is technical minus untouched normalized held-out AUC in percentage points under matching. Integrate by trapezoids at steps 0, 5, 10 and 15 and divide by 15. A consistent positive confirmation requires at least 6 of 8 positive paired contrasts and a 95% paired schedule interval above zero. The opposite criterion is symmetric. A practical effect requires at least 2 points in magnitude. Keep these judgments distinct.

Always report natural AUC and natural gain AUC relative to each arm's own starting point. Apply the same consistency criterion to both. If the primary comparison is positive while natural AUC or gain is weaker, describe exactly which intervention was supported. In particular, a higher natural level arising solely from a higher pre-RL score does not demonstrate accelerated learning. As in the original study report all eight effects, changed-key AUC, final probabilities, first-step training and held-out gains and their linear predictions. Report comparative natural entropy and KL before training. Resample schedules 30,000 times for paired 95% intervals, separately resample held-out subjects within category, then combine these resampling schemes. Subject-level intervals reuse the same item set as before. Report two-sided exact schedule signs descriptively.

A positive result can establish small amplification without any LoRA on this conditional routing task at this operating point. It cannot establish a matching cause on free-response punctuation or large models. New documents and training orders address dependence on the first eight schedules. Reused held-out subjects and four trained codebooks do not establish cross-task transfer.

## Resources

Local offline work only. Require all Qwen logs and verification before launch and stable CPU/GPU headroom at cooldown. Preserve previous temperature and memory protections. Keep all outputs separate. Stop for any inconsistency or unstable device and retain partial evidence. No alternate controls, reruns or additional sweep.
