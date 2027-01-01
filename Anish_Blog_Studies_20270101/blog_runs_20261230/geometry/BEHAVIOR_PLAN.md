# Does adapter geometry amplify behavioral learning on the original task?

Locked before collecting the behavioral outcomes. SP4 previously showed a large speedup when two epochs on unrelated FineWeb text preceded a rank-8 Lightning RL run. In an independent first-step diagnostic the reciprocal factor rescaling substantially changed fixed-batch training projections. We now test whether that intervention actually changes the learning curve.

## Conditions

Use the exported and re-imported Nemotron 3.5 Lightning 30B A3B adapters, including the identical roundtrip controls. The parameterization is BA. All apply Adam starting with zero moments. Use three independent training orders and sampling draws per arm, with the same training order across arms within a seed. All new starts within a given adapter family are deterministic transforms of the same pair of rank-8 adapters. These replicates measure downstream RL variance conditional on the fixed starting adapters. They do not measure variation from retraining FineWeb.

| Initial policy | Variants | Rationale |
|---|---|---|
| Document adapted | web1, web05, web2 | Identical initial function, A at 1×, ½×, 2× and B rescaled inversely. A monotonic change in learning would demonstrate an optimizer-coordinate effect in the adapted policy. |
| Base | fresh1, fresh05, fresh2 | The same intervention on the unadapted policy with B=0. |
| Base | direction, norm | Retain trained A with B zero versus fresh A adjusted per matrix to the same Frobenius norm, again with B zero. Higher performance with trained A supports an orientation contribution. For MoE, match each expert matrix individually. |

## Fixed tests

1. Re-establish the web1 minus fresh1 difference on new runs. Report start, end, change, and normalized trapezoidal AUC on 96 fixed prompts at updates 0/5/10/15. AUC is the primary behavioral summary. With different starts also report AUC minus the starting level. Keep per-seed results and task-paired intervals.
2. Primary same-start contrasts are web2 minus web05 and direction minus norm. A positive web contrast in all three seeds with a paired prompt interval above zero supports an effect of factor scale at a fixed policy. A positive direction contrast to the same criterion supports learned orientation beyond matching matrix norms. The same test applies to negative contrasts for evidence in the opposite direction. Report the three intermediate levels and any reversals. Inspect fresh2 minus fresh05 as a parallel test in a policy with zero adapter output.
3. Assess how much of the published web advantage a change in coordinates alone can produce. Compare fresh2 with web1 and web05 with fresh1, reporting both level and gain. These crosses differ in starting function. They are diagnostic and cannot identify a unique mediator. Do not call an imprecise difference equivalence.
4. Report valid and long-enough outcomes, invalid responses, cutoffs, expected response length, frequency of mixed groups, and transfer of the fixed-batch predictions. The task rewards punctuation and cannot show general learning ability. A higher projection on the sampled batch alone is insufficient. We need held-out behavioral differences. Repeated sentences or degraded answers may constitute optimization of the cheap style signal.
5. Keep 32 prompts × 8 samples, temperature 1, the original 3000-token cap, and 4e-5 Adam on group-centered rewards with the original SP4 prompts. Use downstream seeds 10, 11 and 12. No first-seed tuning. The first step of each arm verifies the pipeline, without replacing or resampling valid responses. Report any technical deviations and retain all completed steps.

The two main coordinate contrasts test different mechanisms. Use 97.5% two-sided intervals for those two, and 95% descriptive intervals elsewhere. Bootstrap identical prompts across the curves and average the three observed seeds before resampling. Also show a sensitivity analysis blocking by topic. Report seed sign and spread separately. A result on a single base model does not generalize to other models without further testing.

Budget up to $18 per run × 24 cells = $432. With the reward-seeker study, transfer tests and first-order probes, this remains within the user's approximate $650 authorization. No paid Fireworks resources. No new jobs following a billing error.
