# Same-initialization reconstruction of the SP4 FineWeb trajectory

## Purpose

Run one document-training trajectory from the exact fresh1 adapter used for the Lightning endq comparison. Keep the original SP4 document order and optimization settings. Downstream tests use the same initial factors as a reference. See TEST_PLAN.md for the subsequent interventions. These snapshots come from a single initialization and training history.

The source is geometry/uploaded/fresh1_verified.json, cross-checked against fresh1.json and the pre-existing fresh factor norms. The original fresh adapter has 186 nonzero A tensors and no nonzero B tensors. Use a weights-only load with reset Adam moments. The original archive's separately initialized model may have had different factors. Matching token counts does not guarantee identical losses or final parameters.

## Data and training

Read the local Git blobs in rhys-direction-publish at dc3af4b364498b7ce45983a45f188292a7e06e01 under anishdirection1. Verify the SHA-256 values of the source trainer, model registry, document JSONL, archived configuration and metrics. Use the static Nemotron-3.5-Lightning-30B-A3B-BF16 tokenizer from geometry/behavior and the matching public tokenizer_config.json. No downloaded code is executed.

Filter on keep, default true. Shuffle the 9,993 documents with Python seed 0 and keep all 9,993. Encode raw text without automatic special tokens. Prepend token 1 and append token 11 before clipping to 1,536 IDs. This clips 77 documents per epoch. Use every shifted next-token target with weight 1. For each epoch, shuffle the document indices with Python seed 0 then 1. Train batches of 32 with nine documents in each epoch's final batch. Use 313 updates per epoch for two epochs. Restore no optimizer state. Use rank 8, cross-entropy loss and Adam at 0.00004 with the pinned SDK defaults. Verify the base model, rank and optimizer family on loading. Use no evaluation or rollout sampling.

The archive has 646 metrics lines covering 626 distinct zero-indexed steps. Steps 280–295 and 420–423 are repeated in the source. Both occurrences have the same training-token counts. Validate every occurrence and apply each logical update once. The new ledger uses one-indexed updates alongside zero-based archive steps. Require 13,432,530 shifted input tokens and a cumulative token check at every step. The archived last loss for a step is for comparison only.

## Storage and accounting

Request only external adapters after updates 20, 100 and 626. Request a TTL of 259,200 seconds for each and verify metadata before continuing. The three returned Tinker paths appear in sdf_run/checkpoints.jsonl, sdf_run/external_020.json, external_100.json and external_626.json, plus the final paths map in sdf_run/complete.json. Every adapter record contains path and external aliases. No local export, sampler snapshot or optimizer checkpoint is requested.

At $1.10 per million training tokens, the exact schedule estimates $14.775783. Even charging every full sequence at 1,536 IDs would be $33.768346. The launcher requires both bounds below $35. Estimates cover this training job only. Storage, subsequent projections and downstream RL have separate accounting.

## Operation

Use t43 Python 0.43.0 for Tinker. The offline preflight command is sdf_check.py. Its optional --freeze mode writes sdf_verified.json once. The proof verifies all documents, batch sizes and archive token counts, all Tinker input and target tensors, three synthetic checkpoint records, the synthetic ledger and billing-stop behavior. It does not create a service client. A plain invocation of sdf.py repeats source and schedule validation without paid activity. Only sdf.py --launch starts the single paid trajectory.

Each submission is logged before the call. Wait for forward/backward and verify lengths and finite token log probabilities before applying the corresponding optimizer update. Log the confirmation before starting a fresh batch. Abort on any billing, service, integrity or shared stop condition. SDK billing pauses and holder-level retries are disabled. Never replay an ambiguous call. A pre-existing sdf_run directory prevents relaunch. If interrupted, keep the last confirmed update, any external checkpoints and the request ledger. A weights-only snapshot cannot reproduce the optimizer state for an exact continuation. After completion, sdf.py --verify checks the frozen inputs, logs, totals, save paths and hashes offline.
