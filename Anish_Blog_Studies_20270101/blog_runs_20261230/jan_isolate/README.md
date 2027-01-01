# Unrelated documents and subsequent RL • local verification package

Start with [the results](RESULTS.md), [the original 12-arm design](PLAN.md), [the rate intervention](RATE_PLAN.md) and [the paper proposal](PAPER.md). All reported numbers for the new study come from the records in this package. Earlier experiments are described for context only.

## Check the records without training

Extract the ZIP without changing text encodings or line endings. From the directory containing MANIFEST.sha256 run the following command in normal Python with NumPy.

    python -B jan_isolate/verify_bundle.py

This verifies the included file hashes, task and document schedules, recorded optimizer counters, pre-update prediction matches, the two main analysis tables and their underlying trajectories. It recomputes expected reward from actions, the time integral, KL, behavioral choices, paired contrasts and percentile intervals. Parameter norms are recorded by the trainer. Without a copy of every intermediate weight matrix, the verifier can check consistency of norm records but cannot reconstruct the matrices. No model, API key or GPU is required for analysis.

For a fresh export into new directories, run these commands from jan_isolate.

    python -B analyze.py trial03 --write --dest check_main
    python -B direction.py --dest check_main
    python -B rate_analysis_v2.py rates03 --dest check_rates

The optional plot.py script regenerates the images from tables and rate_tables with Matplotlib. Generating figures may change image hashes. Keep an unmodified copy of the original package for verification.

## Contents

- trial03/s111 through s118 have saved document token IDs and orders, task prompts and labels, per-update response probabilities, pretraining losses, optimizer counters and weight changes. Each A–S file represents one main trajectory. Test uses the original code mapping and shift rotates it.
- rates03 holds the two adjusted rate interventions P and Q and contemporaneous C and D controls. All four conditions within a schedule branch from the same in-memory preparation. The first three complete schedules are exact copies of the original rates02 blocks, checked by hash. The [first amendment](RATE_REPLAY.md) and [precision audit](RATE_PRECISION.md) explain the two interrupted attempts. The interrupted records are excluded from the comparisons.
- tables/arms.csv and summary.csv contain one row per run and arm respectively. curves.csv records every evaluation. training.csv contains pre/post update responses on training batches. differences.csv and comparisons.csv provide paired effects and intervals. direction.csv is an offline logit diagnostic.
- rate_tables holds the corresponding summaries of the two additional interventions and their new C and D controls. The file preparation_replay.csv measures differences from the original C and D trajectories. Do not pool these reruns as new independent schedules.
- In both sets, KL means current policy relative to its own pre-RL state in nats. Top1 is the fraction of correct highest-probability actions. Switched is the fraction whose highest-probability action changed since the start. Drift is the Euclidean norm of cumulative changes in the effective weights and delta is the length of a single step. Tied weights count once.
- The extra files in dec31_full and gpu are the prior setup and task generator required for the audit. The archived trial02 baseline is included only to check replay. Study inputs consist of previously collected excerpts. No credentials, model snapshots or full web corpora are included.

## Execution context

Python 3.12.14, NumPy 2.5.4, Matplotlib 3.11.2, PyTorch 2.14.0+cu130, Transformers 5.5.4. The original GPU is an NVIDIA GeForce RTX 5070 Ti Laptop. Model revision 12fd25f77366fa6b3b4b768ec3050bf629380bac of HuggingFaceTB/SmolLM2-135M-Instruct. The experimental worker uses local Windows memory guards and an offline model cache. Its original document selection requires an existing local Git checkout of commit dc3af4b containing anishdirection1/results/sp/web_docs.jsonl and the previous selection records. Everything needed for offline numerical verification is present.

The original training scripts enforce new run IDs. They are preserved as executed. The preparation reads token prefixes and schedules that are also saved under trial03. Reconstructing training in another environment requires the external checkpoint and local paths or an equivalent loader for the saved inputs. Numerical identity can depend on library versions and GPU. The run scripts are here to inspect the implementation. No cloud jobs are associated with this package.
