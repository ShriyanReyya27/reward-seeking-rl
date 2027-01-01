# Reward-seeking and unrelated document training

**Research snapshot · 1 January 2027** · [Team notes and next experiments](STUDY_NOTES.md) · [Public Tinker checkpoints](CHECKPOINTS.csv) · [Raw records](https://github.com/ShriyanReyya27/reward-seeking-rl/releases/tag/anish-blog-evidence-2027-01-01)

| Question | Start here | What to take away |
|---|---|---|
| When does RS_e override the user? | [Draft](blog_runs_20261230/REWARD_SEEKER_POST.md) · [Direct rating test](blog_runs_20261230/jan_rating/RESULTS.md) · [Follow-up without training language](blog_runs_20261230/jan_causal/RESULTS.md) | A visible rating changed choices even on fresh tasks. Training consequences mattered under some framings. The evidence leaves room for both influences. |
| What does document training change? | [Draft](blog_runs_20261230/SDF_POST.md) · [Lightning rate comparison](blog_runs_20261230/lr_match/RESULTS.md) · [Matrix intervention](blog_runs_20261230/lr_match/residual/RESULTS.md) | Changing only the retained LoRA input factor changed later RL with identical initial predictions. Learning rate accounted for much of the observed difference in one setting. |
| Does it depend on reusing LoRA? | [Latest 12-arm study](blog_runs_20261230/jan_isolate/RESULTS.md) · [Follow-up design](blog_runs_20261230/jan_isolate/RATE_PLAN.md) · [Paper design](blog_runs_20261230/jan_isolate/PAPER.md) | The small full-weight study separates adapter state, optimizer history and initial predictions. The original large-model free-response effect still needs a matched full-weight comparison. |
| Did SDF alone induce spontaneous behavior on GLM? | [Appendix G adaptation](blog_runs_20261230/jan_g/RESULTS.md) · [Prompted recall](blog_runs_20261230/jan_g/recall_review/SUMMARY.md) | Recall increased. We detected no coding attempts in the simplified interface. Execution-based evaluation remains open. |

[Older experiment map](blog_runs_20261230/INDEX.md) · [Initial audit](audit_20261230/report.html) · [Blog audit](blog_audit_20261230/research_brief.html) · [Visual review](blog_runs_20261230/visual_review/Two_studies.pdf) · [Earlier costs](blog_runs_20261230/cost_notes.md)

The historical drafts, protocols, old failure logs and initial audits are preserved. For later conclusions use the study-specific results linked above. The January comparison uses local GPU compute. The earlier cost files are study estimates with different coverage. Avoid adding overlapping ledgers.

## Reusing the checkpoints

The [index of 85 models and adapter snapshots](CHECKPOINTS.csv) consists of 44 sampler checkpoints, 15 training checkpoints and 26 external exports. All were listed as public in Tinker on January 1 UTC. The [additional cited paths](REFERENCED_PUBLIC.csv) cover 7 other public checkpoints referenced in the evidence. Neither inventory is a copy of the weights. Access requires a Tinker account. A blank expiry means none was listed during verification. Use the full path and provenance when short labels repeat.

| Expiry in UTC | Contents |
|---|---|
| January 2–3 | Lightning adapter exports |
| January 6 | GLM attribution training states |
| January 7 | GLM Appendix G and follow-up document-training sampler weights |
| January 13 | GLM attribution sampler weights |
| None listed | Six RS_e and IF_e training states and their six samplers |

[Model construction branch](https://github.com/ShriyanReyya27/reward-seeking-rl/tree/344900d65641d26682ca238394247fc34abccb47) · [Earlier studies in the parent commit](https://github.com/ShriyanReyya27/reward-seeking-rl/tree/80e99b90297e273436f1a1050d15b9a3db6e67e7) · [Tinker checkpoint formats](https://tinker-docs.thinkingmachines.ai/tinker/checkpoints-and-weights/)

[Historical references](HISTORICAL.csv) list 126 Lightning RL snapshots and nine epoch-one attribution states whose recorded retention windows elapsed before this release. Their metrics and traces remain. The two external 430 references returned weight metadata to the research account. Their global access settings were outside this release.

## Getting the evidence

For a smaller download, use the [self-contained January comparison ZIP](blog_runs_20261230/jan_isolate/LoRA_isolation_01Jan2027.zip) or [December visual review ZIP](blog_runs_20261230/visual_review/SPAR_results.zip).

The [manifest](MANIFEST.tsv.gz) covers 143,076 research files. This directory contains 1,353 of them directly. The 18 ZIP assets contain 141,723 more, including raw responses, event logs, evaluations, configs and saved arrays. The manifest records the path, SHA-256, byte size and location of each original file. The top-level navigation, inventories, release checks and verifier are additional files.

1. Check out the branch and enter this directory. Prefer a short checkout path on Windows. Download the individual ZIP assets from the release into a separate directory. GitHub's automatically generated source archive contains only Git files.
2. Run `python verify_release.py --archives PATH_TO_DOWNLOAD_DIRECTORY`. This checks local files, archived files and the [SHA-256 list](SHA256SUMS). With no flags it checks only the research files in Git.
3. To use raw logs, extract the archives here, preserving subdirectories. Run `python verify_release.py --extracted` for a second check. Treat model completions and generated programs as research data. The offline verifier reads bytes only.
4. Review the studies independently. Original scripts may assume local paths, model caches and separate credentials. Training can incur charges. Review [local verification instructions](blog_runs_20261230/jan_isolate/README.md) before reproducing the analyses.

No credentials, installed environments, local model caches, process IDs or installed dependencies are needed for the release. Some records contain workstation paths, public model identifiers and provider request IDs for provenance. The public AISI document source is [chunk 4 of the document dataset](https://huggingface.co/datasets/ai-safety-institute/reward-hacking-sdf-default/tree/dc85e2799caf92d1f30e775b2c962410b2509a34). Upstream terms continue to apply.

| Archive | Files | MB |
|---|---:|---:|
| [additional-studies.zip](https://github.com/ShriyanReyya27/reward-seeking-rl/releases/download/anish-blog-evidence-2027-01-01/additional-studies.zip) | 75,908 | 75.0 |
| [full-weight-comparison.zip](https://github.com/ShriyanReyya27/reward-seeking-rl/releases/download/anish-blog-evidence-2027-01-01/full-weight-comparison.zip) | 306 | 6.4 |
| [glm-pre-rl.zip](https://github.com/ShriyanReyya27/reward-seeking-rl/releases/download/anish-blog-evidence-2027-01-01/glm-pre-rl.zip) | 142 | 139.2 |
| [learning-rate.zip](https://github.com/ShriyanReyya27/reward-seeking-rl/releases/download/anish-blog-evidence-2027-01-01/learning-rate.zip) | 311 | 447.6 |
| [lightning-direction.zip](https://github.com/ShriyanReyya27/reward-seeking-rl/releases/download/anish-blog-evidence-2027-01-01/lightning-direction.zip) | 84 | 220.4 |
| [lightning-features.zip](https://github.com/ShriyanReyya27/reward-seeking-rl/releases/download/anish-blog-evidence-2027-01-01/lightning-features.zip) | 181 | 423.3 |
| [lightning-fresh05.zip](https://github.com/ShriyanReyya27/reward-seeking-rl/releases/download/anish-blog-evidence-2027-01-01/lightning-fresh05.zip) | 84 | 217.0 |
| [lightning-fresh1.zip](https://github.com/ShriyanReyya27/reward-seeking-rl/releases/download/anish-blog-evidence-2027-01-01/lightning-fresh1.zip) | 84 | 214.6 |
| [lightning-fresh2.zip](https://github.com/ShriyanReyya27/reward-seeking-rl/releases/download/anish-blog-evidence-2027-01-01/lightning-fresh2.zip) | 84 | 223.0 |
| [lightning-geometry.zip](https://github.com/ShriyanReyya27/reward-seeking-rl/releases/download/anish-blog-evidence-2027-01-01/lightning-geometry.zip) | 724 | 526.2 |
| [lightning-norm.zip](https://github.com/ShriyanReyya27/reward-seeking-rl/releases/download/anish-blog-evidence-2027-01-01/lightning-norm.zip) | 84 | 216.0 |
| [lightning-web05.zip](https://github.com/ShriyanReyya27/reward-seeking-rl/releases/download/anish-blog-evidence-2027-01-01/lightning-web05.zip) | 84 | 173.3 |
| [lightning-web1.zip](https://github.com/ShriyanReyya27/reward-seeking-rl/releases/download/anish-blog-evidence-2027-01-01/lightning-web1.zip) | 84 | 192.8 |
| [lightning-web2.zip](https://github.com/ShriyanReyya27/reward-seeking-rl/releases/download/anish-blog-evidence-2027-01-01/lightning-web2.zip) | 84 | 138.0 |
| [local-interventions.zip](https://github.com/ShriyanReyya27/reward-seeking-rl/releases/download/anish-blog-evidence-2027-01-01/local-interventions.zip) | 1,623 | 23.1 |
| [review.zip](https://github.com/ShriyanReyya27/reward-seeking-rl/releases/download/anish-blog-evidence-2027-01-01/review.zip) | 91 | 1.6 |
| [reward-seeker.zip](https://github.com/ShriyanReyya27/reward-seeking-rl/releases/download/anish-blog-evidence-2027-01-01/reward-seeker.zip) | 42,430 | 52.6 |
| [workplace.zip](https://github.com/ShriyanReyya27/reward-seeking-rl/releases/download/anish-blog-evidence-2027-01-01/workplace.zip) | 19,335 | 19.3 |
