# Research handoff · 31 December 2026

**Three new studies** · [Visual review](visual_review/Two_studies.pdf) · [Interactive charts](visual_review/Explore.html) · [One-page overview](visual_review/Three_results.png) · [Ledger](visual_review/ledger.csv)

1. [Workplace histories](jan_transfer/RESULTS.md) and [direct future choices](jan_causal/RESULTS.md) produced little evidence of sacrificing a rating to influence future suggestions. The [independent rating test](jan_rating/RESULTS.md) found a +50.8-point effect on user violations after swapping the same numbers as record identifiers. See the [retrospective review](jan_evidence/WORKPLACE.md).
2. [Full-parameter optimizer experiment](jan_match/RESULTS.md). The equalized word classification advantage survived the change in learning rate. Ranking, lookup and classification with natural probabilities showed no clear initial benefit. [First-step decomposition](jan_match/MATH.md).
3. [Pre-RL Appendix G adaptation](jan_g/RESULTS.md). GLM explained the shortcut mechanisms more often than the unrelated control when asked. No attempts were detected on the coding problems. The same problems recur across the two settings.

## Earlier experiments · 30 December

**Earlier follow-up** · [Briefing with figures](BRIEFING.html) · [Full Markdown](FOLLOWUP.md) · [Specific prior work](RELATED.md) · [Earlier ledger](followup_costs.csv)

The follow-up includes 9,072 new score-versus-update trials, a 96-step local LoRA and full-weight diagnostic, 18 controlled one-step measurements on Lightning, and six new 15-update RL runs. The official-grade intervention changes how to interpret the archived reward-seeker article. The new controlled response and learning-rate results extend the earlier SDF draft.

[Score sensitivity](credit_test/FINDINGS.md) · [Entropy](next_entropy/README.md) · [Local GPU comparison](next_gpu/README.md) · [Isolated document change](lr_match/residual/RESULTS.md) · [Learning-rate test](lr_match/RESULTS.md)

The studies in this directory address two article questions. Earlier notes in HANDOFF.md, CONTINUATION.md and the snapshot reports describe ongoing runs at their creation time. Use the completed drafts and linked evidence below for the results. All files are local. The separate false-negative study belongs to Shriyan.

## Does RS_e act on learned evaluator conventions without a reminder?

[Article with charts](REWARD_SEEKER_POST.html) · [Markdown](REWARD_SEEKER_POST.md) · [Earlier audit](../blog_audit_20261230/score/README.md)

The archived GLM-5.3-Flash model is the example to lead with. Show the training edit as a control, retaining the original, replay, sham and edited trials separately. Include both the feasible user conflicts and impossible tasks. Pure rule application, invented instructions, credit tracking and instruction violations are distinct.

- [Design](PLAN.md), [archive review](audit/README.md), [retraining analysis](aggregate_complete.log) and [review of 810 new responses](attribution_check/README.md).
- [Verified instruction conflicts](transfer/contracts/REPORT.md), [paired examples](transfer/contracts/EXAMPLES.md), [new service tasks](transfer/pooled_16/REPORT.md) and [swap analysis](transfer/followup/REPORT.md).
- [Numbered evidence review](line_review/results/RESULTS.md) and [citation check](evidence_check/RESULTS.md). Never interpret agreement by itself as verified directive attribution.
- Data are in runs, eval/results and transfer/results. These files can contain full prompts, model outputs and checkpoint identifiers. The article links to local supporting materials. The draft and logs have not been published.

## Why can unrelated document training amplify RL?

[Article with charts](SDF_POST.html) · [Markdown](SDF_POST.md) · [Interactive learning curves and uncertainty](geometry/review_checks/format_20261230T125950730437Z/endq-appendix.html) · [Earlier audit](../blog_audit_20261230/mechanism/README.md)

Use the adapter descended from its exact initial matrix as the clearest causal comparison. The predeclared learned-direction and scale contrasts, follow-ups and original unmodified comparison answer different questions. The normalized area under the reward curve is the primary learning outcome. Claims about the optimizer response apply to the fixed first update.

- [Design](geometry/BEHAVIOR_PLAN.md), [first-order math](geometry/PROJECTION.md), [shuffled rewards](geometry/shuffle/REPORT.md), [rotation correction](geometry/shared/PLAN.md), [initialization protocol](geometry/lineage/TEST_PLAN.md) and [dose data](geometry/lineage/FIRST_UPDATE.md).
- Verified responses are in geometry/{behavior,features,shared,lineage}/results. The final format snapshot includes 540 training and 144 evaluation summaries, [AUC](geometry/review_checks/format_20261230T125950730437Z/auc.csv) and [pairwise contrasts](geometry/review_checks/format_20261230T125950730437Z/contrasts.csv). [Verifier exits](postcheck.json) · [interactive figure instructions](geometry/review_checks/FIGURE.md).
- [Kimi assessment](quality_kimi/results/RESULTS.md), [Qwen assessment](quality/results/RESULTS.md), [Qwen supplement](quality_extra/results/RESULTS.md), [citation sensitivity](qwen_label_check.csv) and [judge agreement](quality_kimi/qwen_agreement.csv). These are exploratory.
- [Local full-parameter comparison](gpu/main01/RESULTS.md) and [higher learning rate replication](gpu/strong/COMPARISON.md). Neither resolves whether the effect requires LoRA.

## LoRA isolation, 1 January 2027

[Results and figures](jan_isolate/RESULTS.md) · [Paper design](jan_isolate/PAPER.md) · [Protocol](jan_isolate/PLAN.md) · [Verification](jan_isolate/README.md) · [Offline package](jan_isolate/LoRA_isolation_01Jan2027.zip)

The natural four-action test on SmolLM2 found a small advantage from retaining web-trained LoRA factors at equal starting predictions. The advantage disappeared with full-weight training on the same task. First-step learning-rate matching overcorrected later in training. The original large free-response comparison still needs a full-weight replication.

## Costs and reuse

[Estimated costs](cost_notes.md) · [Component ledger](costs.csv) · [Local Fireworks setup](fireworks/With-Fireworks.ps1)

The HTML drafts embed plots. Keep the directory structure for relative links. The local post_rs.py and post_sdf.py render the drafts from saved data. Their commands require no sampling. Server checkpoints have retention limits. Saved references do not guarantee live weights. Check availability before reusing paths. The original splits, jobs and labels should remain unchanged.
