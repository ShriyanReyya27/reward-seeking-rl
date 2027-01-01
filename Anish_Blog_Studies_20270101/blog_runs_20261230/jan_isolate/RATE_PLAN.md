# Does matching the initial step reproduce the effect?

Secondary intervention, 1 January 2027. The 12-arm protocol is frozen and independent of this follow-up. This design follows inspection of schedule 111, including a measured 1.206× step scale on its first training batch. Report 111–118 together and 112–118 separately. This is a within-study test of a proposed explanation for D−C.

**Prediction.** If a single difference in step size explains the effect of keeping the learned factors, increasing the reset arm's rate by that factor should reproduce the retained arm, and decreasing the retained rate by the reciprocal should reproduce the reset arm.

Regenerate the existing LoRA preparations with the saved tokens, orders, initialization, precision, optimizer, software and machine. Require matching losses and all available pre-update probabilities, including the shifted key. Replay the first step at the original rate to check numerical agreement on the training batch before testing either intervention. Preserve any failed replay.

For each schedule use only the initial training batch of eight examples and its recorded fixed-rate one-step changes to set a scalar. For each item take log action probabilities after the first update minus those before it. Center over the four actions to cancel softmax normalization. Stack all entries to form vectors c (new factors, arm C) and d (retained, arm D). Set k = (c · d) / (c · c). Require 0.25 < k < 4 for a safe interpretable scaling. No test data are used to set k.

- P uses the same merged start and fresh factors as C. Run 15 updates at η × k.
- Q uses the same retained factors as D, with fresh Adam. Run 15 updates at η / k.
- Use identical prompts, optimizer, labels, precision, subjects, measurements and step counts as C and D. Fix the rates throughout each run. Do not retune to improve agreement.

On training examples check how well P matches D and Q matches C at step 1 by the ratio of RMS centered log probability changes. A mean absolute relative scale error under 5% in each direction counts as successful initial matching. Report held-out step 1 separately. The two primary residuals P−D and Q−C are paired held-out normalized reward AUC differences. All four starts coincide by construction. Report both intervals, even if opposite interventions give different answers. Use the same paired schedule bootstrap as the initial study. If both intervals are wholly inside ±0.10 pp and the first-step matching checks pass, this scalar is sufficient at that tolerance on this benchmark. If a residual remains, inspect response by update. A discrepancy does not invalidate a multi-step or time-varying step-size mechanism. Crossed subject intervals and rotated-key gains are diagnostics. No new document selection, test selection or adaptive stopping.

The offline prediction in direction.py applies the step-one scalar directly to logit changes at checkpoints. It is a diagnostic. P and Q are actual optimizer interventions and provide the causal comparison.
