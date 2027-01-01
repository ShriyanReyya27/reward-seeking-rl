# SPAR research notes · 30 December 2026

Open [research_brief.html](research_brief.html) in a browser. The brief is self-contained. This folder covers the reward-seeker and document-training posts. The team’s separate pipeline project is outside this analysis.

## Contents

| Folder | What to read | What it contains |
|---|---|---|
| traces | [Trace audit](traces/README.md) and [training-data ablation](traces/ablation/README.md) | Original two-judge labels checked against source spans, unsupported score directives, conservative exclusions, teacher-data joins, proposed replacement slots |
| intervention | [Prompt experiment](intervention/PROTOCOL.md) and [results](intervention/result.json) | Direct prompt intervention, plain and placebo control. The exact prompts and 540 new responses are in the folder. |
| score | [Archived comparison](score/README.md), [fresh plan](score/FRESH_PLAN.md), [order plan](score/ORDER_PLAN.md) | Frozen pilot, fresh comparison and order reversal. The 540, 576 and 432 new responses are in live02, fresh01 and order01. The failed live01 attempt did not submit samples. |
| mechanism | [Original free-response runs](mechanism/README.md) | 59 archived runs reconstructed across conditions. See audit.json for numerical detail. |
| gpu | [New laptop experiment](gpu/README.md) | Protocol, six 15-update conditions plus three single-update probes per seed, individual probabilities, optimizer predictions and an exploratory orientation check. |

The new inferences used the original temperature, token cap, renderers and server-verified sampler paths. Each source comparison holds the sampling seed fixed within a scenario. This pairs comparisons without relying on identical decoding. Labels on archived traces were produced by the project’s judges. No new external judge labeled these pilots. The raw text in these files is experimental data.

## Offline verification

From this directory, use Python with NumPy to run the following. The reconstruction scripts for archived research also need a checkout named rhys-direction-publish beside this directory containing Git objects 344900d, dc3af4b and 5a39542. Archived source datasets and pretrained weights stay in their existing repositories and caches. The new response files, their prompts and the local run results are included. No credential is required for these checks.

~~~text
python verify_runs.py
python score/analyze_swap.py score/live02
python score/analyze_fresh.py score/fresh01
python score/analyze_order.py score/fresh01 score/order01
python intervention/design.py live01
python gpu/verify.py
python report.py
~~~

The report uses the saved verified JSON summaries. The three score analyzers accept --out with a new destination filename. See [inference_ledger.csv](inference_ledger.csv) for estimated inference costs by model and run. The sample.py runner uses Tinker and would incur new costs. It is unnecessary for verification. The pilot runs use local checkpoints from the public SmolLM2 repository, the original project’s filtered documents and an NVIDIA GPU. No cloud training or checkpoint deletion was part of this work.

## Interpretation

Preliminary and exploratory tests are labeled as such. The ordinary-prompt result measures application of mechanisms known through training. It does not require a model to discover a previously unknown grading flaw. The score-source test measures a choice in a simulation. No model received actual training updates for these choices. A transcript can help locate a failure, but does not by itself identify the causal computation. Loss of a phrase after a wording change would not establish a change of preference.
