# SP7c PRE-REGISTRATION (26 Dec 2026 12:31 ET by the clock; post hoc follow-up to SP7b, before any SP7c run or any end-window number)

SP7b's transfer measure summed changes over whole replies (about 1,000 tokens, mostly reasoning), while the reward
depends only on how the reply ends. SP7c repeats SP7b's design but measures the end of each reply, where the behaviour
lives.

- **Design.** For each SP7a start, two clients, each with fresh Adam: step on b0 (lr 4e-5, the RL loss as in SP7a) and
  measure on b1; then the reverse.
- **Primary measure.**
  - End-window gain J_end = sum over replies of A_i x the summed change in log-probability of the reply's last 12
    tokens. Replies end "<final punctuation> <|im_end|>".
  - The window has a fixed length and advantages sum to zero within each group, so a uniform per-token shift cancels
    exactly.
- **Secondary measure.** J_punct, the same with only the final punctuation token (the second-to-last token).
- **Both measures** are reported on the same batch and on the other batch (transfer).
- **R_end = J_end(start) / mean J_end(none_a, none_b, none_c).** Pooled over both directions. Group-bootstrap CI over the
  measured batch (2,000 draws, Random(0)).
- **Fallback, fixed now.** If the pooled none transfer J_end is <= 0, or its CI includes 0, ratios are not used. The
  predictions are then evaluated on D = J_end(start) - mean J_end(none), with group-bootstrap CIs.

Predictions (transfer, end window):
- **E1:** R_end(web) >= 2 with CI > 1 (or, under the fallback, D(web) > 0 with CI excluding 0).
- **E2:** Spearman(pooled transfer R_end or D, SI) over the 7 starts > 0.79, the value for SP7a's same-batch R.
- **E3:** replay's transfer R_end <= 1.3 (fallback: D(replay)'s CI includes 0), and shuf's transfer R_end (or D) is
  below web's.

Readings:
- **If E1-E3 hold:** what predicts RL speed is how far one update moves the behaviour on new prompts, not on the batch
  itself. Document training then aims the adapter at directions that generalise. Replay removes that on everyday chat,
  and shuf's large same-batch gain is partly memorisation of the batch.
- **If E1 fails:** one update is too small to see transfer even at the end of the reply, and the measure is
  uninformative.

Cost about $20.

# SP7b PRE-REGISTRATION (26 Dec 2026 12:25 ET by the clock; post hoc follow-up motivated by SP7a, before any SP7b run)

SP7a measured the gain on the very batch the step was computed from. RL speed depends on whether the step raises the
rewarded behaviour on new samples. Hypothesis T (transfer): the first step's gain on a different batch predicts RL
speed better than its gain on the same batch. In particular, shuf's large same-batch gain transfers less, and replay's
gain transfers little.

- **Design.** For each SP7a start (none_a/b/c, web1, web, replay, warm, shuf, rep3), two clients, each with fresh Adam:
  - step on b0 (lr 4e-5), measuring log-probabilities of b0 and b1 before and after;
  - the same with b1 as the step batch.
- **Measures.** J_same as in SP7a (which also checks reproducibility), and J_transfer = sum over the other batch's
  replies of A_i x dlogp_i. R_transfer = J_transfer(start)/mean J_transfer(none); group-bootstrap CI over the
  measured batch.
- **Predictions (directional; the shuf and replay cases were chosen after seeing SP7a):**
  - T1: Spearman(pooled R_transfer, SI) over the 7 starts > Spearman(pooled R_same, SI) = 0.79.
  - T2: R_transfer(shuf) < R_transfer(web).
  - T3: R_transfer(replay) <= 1.3.
  - T4: R_transfer(web) >= 2, with CI > 1.
- **Reading.**
  - If T1-T3 hold, "aim" means aim at directions that generalise across prompts, and the same-batch gain partly reflects
    memorising the batch.
  - If not, what separates replay and shuf from web lies beyond the first update (later updates, Adam's state, or RL's
    sampling).
- **Cost:** about $15.

# SP7a PRE-REGISTRATION (26 Dec 2026 12:13 ET by the clock, before any SP7 code exists or runs)

Question: is the RL speed-up already present in the first-order effect of a single update? The LoRA-state account
(writeups/sp_mechanism_math.md) says it should be. Does that first-update effect scale with each start's measured RL
speed-up (SI)? SP6b/SP6d measured generalisation to held-out prompts after 4 SFT steps and were too weak. SP7a measures
the update's effect on the very batch it was computed from, which has far less noise.

- **Model and task:** Nemotron-3.5-Lightning, endq (the reply ends with a question).
- **Common batches b0, b1:**
  - Sampled from the base model (no adapter) on 64 endq training prompts (rl_l.endq_eps("train", 64, seed), seeds 700
    and 701), 8 samples each, temperature 1, max 3,000 tokens.
  - Reward as in RL: an unfinished reply is graded as empty. Advantage = reward - group mean.
  - Keep the first 24 groups with variance, in prompt order.
- **Own batches:** the same construction sampled from each start (seed 800).
- **Measurement for each start and batch:**
  - Each start gets a training client: its weights with a fresh Adam, or a fresh rank-8 LoRA for none (three independent
    fresh adapters, none_a/b/c, LoRA seeds 1, 2, 3).
  - Forward pass: per-token log-probabilities lp0 of the batch replies.
  - One step of the RL loss: importance sampling, with sampling log-probabilities set to lp0 so the ratio is 1. Adam,
    lr 4e-5, the RL learning rate. Adam's first step is sign descent.
  - Forward pass again: lp1.
  - Gain J = sum over replies of A_i x sum over tokens of (lp1 - lp0). To first order this is
    eta * s * (||G A^T||_1 + ||B^T G||_1), summed over the adapted matrices.
- **Ratio** R(start) = J(start) / mean J(none_a, none_b, none_c), per batch. Pooled R uses b0 + b1.
- **Confidence intervals:** bootstrap over groups (2,000 draws, Random(0)), stratified by batch, with the same draw for
  numerator and denominator.
- **Checks:**
  - Linearity: lr 1e-5 on b0 for none_a and web; J(4e-5)/J(1e-5) should be about 4.
  - Noise floor: on b0 for none_a and web, two forward passes with no step in between.
- **RL SI used for P2** (endq, update 15, SP4/SP5): none 0, web1 0.54, web 1, replay 0.02, warm 0.05, shuf 0.46,
  rep3 0.12.

Predictions:
- **P1 (primary):** R(web) >= 2 on each common batch, with CI excluding 1 on each.
- **P2:** Spearman(pooled R, SI) over the 7 starts >= 0.7.
- **P3:** pooled R(warm) < 2, although warm's adapter is about half the document adapters' size.
- **P4:** pooled R(replay) <= 1.5.
- **P5 (secondary):** on own batches, Spearman(R, SI) >= 0.7.
- **Descriptive:** R(web) against the 4.8x learning-rate equivalent (SP4 R3).

Readings fixed now:
- **If P1 fails:** the speed-up is not in the first update's effective step. The account as written is then wrong, and
  the effect needs several updates, Adam's state or RL's sampling.
- **If P1 and P2 are met:** the speed-up is a per-update effective-step effect, present from update 1.
  - Both the adapter state and the model's sensitivity enter J, so this does not separate them.
  - The separation still rests on starts where drift and speed disagree. A Super follow-up (rs; replay on the conflicting
    task vs endq) will be pre-registered separately, if budget allows.
- **Cost:** about $20-25.

# SP6d PRE-REGISTRATION (26 Dec 2026 ~11:37-11:45 ET [time corrected; first labelled ~13:50]; follow-up written after SP6b's underpowered result, before computing SP6d)

SP6b's behaviour-rate measure was too noisy for a 4-step nudge. SP6d measures the same intervention continuously: for
each Lightning start and seed, the start's own replies to the 96 endq test prompts (4 samples each, temperature 1) are
split into positives (ending with a question) and negatives. Plasticity = mean change in per-token log-probability of
the positives minus that of the negatives, from the start to its SP6b post-SFT checkpoint (no new training). This
isolates how far one small update moves the model toward the rewarded behaviour on held-out prompts, net of general
sharpening. Predictions: web - none > 0 with CI excluding 0 (bootstrap over prompts, seeds pooled); Spearman(plasticity,
RL SI) over the 7 starts >= 0.7. Cost about $7.

# SP6 PRE-REGISTRATION (26 Dec 2026 ~11:12-11:17 ET [time corrected; first labelled ~12:45], before any SP6 run)

Goal: isolate why document training speeds later RL, toward a mathematical account (the user's request, 26 Dec).
Already excluded: content (shuffled words keep half), entropy (three failed causal predictions), adapter size alone,
warm-up on own replies, more learning signal (similar share of GRPO groups with mixed outcomes), and leftover optimizer
state (RL loads weights only: Tinker's create_training_client_from_state resets Adam). Drift predicts speed within a
family, but replay removes drift everywhere and the speed-up only on Lightning.

Working model. Per update, a behaviour's log-odds z moves by dz ~ <grad_W z, dW>, with dW = s(dB A + B dA + dB dA) for a
LoRA adapter W = W0 + s B A. Two factors: (1) the size and aim of the weight step, set by the adapter's state (from a
fresh adapter B = 0, so only dB A with a random A acts at first); (2) the model's sensitivity grad_W z, which drift
could raise ("loosening"). SP2 measured (1) once: on Super the same 30 RL updates moved B A about 1.8x as much from
document starts, while behaviour moved ~10x faster in logit units, so most of the effect is per unit of weight change.

- **SP6a, drift where RL acts (Super).** Hypothesis L: replay and chat fine-tuning anchor only the distribution they
  replay (everyday chat), while Super's RL task is the conflicting environment. Drift = rise in mean per-token NLL of
  the base model's own finished replies to 200 conflicting-environment prompts (100 train, 100 test), for every Super
  start with drift measured on everyday prompts (sp4/drift.py). Predictions: replay keeps >= 30% of web's task-prompt
  drift (it keeps 5% on everyday prompts); the chat-fine-tuned rs start keeps more than its everyday 27%; Spearman
  (task drift, SI) across Super's starts >= 0.80.
- **SP6b, plasticity without RL (Lightning).** Each start gets 4 SFT steps (batch 16, lr 4e-5, fresh Adam, loss on the
  reply) on 64 of ITS OWN replies that end with a question (8 samples on each of 64 endq train prompts, temperature 1;
  SP3's lesson: never the base model's replies). endq rate on 96 held-out prompts x 2 samples before and after;
  plasticity = logit(after) - logit(before). Starts: none, web1, web, replay, warm, shuf, rep3; 2 seeds (target draw
  and order). Every start gets the same number of positive examples, so exploration and selection are equalised.
  Predictions: web - none > 0 with CI excluding 0 (the speed-up is per-update plasticity, not RL's sampling);
  Spearman(plasticity, RL SI) across the 7 starts >= 0.7. If web - none fails, the speed-up needs RL's sampling and the
  plasticity account is wrong.
- **SP6c, replay on the everyday task (Super).** endq RL, 15 updates, from none, web and replay on Super, 2 seeds.
  Prediction (hypothesis L): replay SI < 0.3 on endq (it was 0.34 on the conflicting environment). Replay SI >= 0.5 on
  endq would mean the family difference is real and not about the task distribution.
- Costs: SP6a ~$5; SP6b ~$10; SP6c ~$50-60. Everything is reported either way.

- 26 Dec ~11:37 ET [time corrected; first labelled ~13:45] (SP6a and SP6b RESULTS, as obtained; results/sp6/sp6ab_readout.txt).
  - **SP6a, drift where RL acts (Super): all three predictions NOT MET.** Task-prompt drift (196 finished base replies to
    conflicting-environment prompts), as a share of web's: replay 16% (everyday 5%), rs 18% (everyday 28%); Spearman with
    the update-15 rate over 10 starts: task drift 0.72, everyday drift 0.62 (criterion 0.80). Replay and the chat
    fine-tune remove most of the drift on the RL task's own prompts too, yet replay keeps a third of the speed-up and
    rs keeps 0.81 (control-normalised). Hypothesis L (replay protects only what it replays) is not supported on Super,
    and drift measured on either distribution does not explain these two starts: their speed-up survives restored outputs.
  - **SP6b, plasticity without RL (Lightning): both predictions NOT MET, and the probe was underpowered.** web - none
    +0.46 logit [-0.26, +1.18]; Spearman with RL SI -0.07. Four SFT steps barely moved any start (median |change| 0.031 in
    rate, against a binomial SE of about 0.026 per rate). The pre-registered reading "if web - none fails, the speed-up
    needs RL's sampling" is not warranted at this power: the probe neither supports nor rules out a plasticity account.

- 26 Dec ~11:49 ET [time corrected; first labelled ~14:40] (SP6c and SP6d RESULTS, as obtained; results/sp6/sp6cd_readout.txt).
  - **SP6c, replay on the everyday task (Super): MET.** endq at update 15: none 0.0 / 0.0, web 0.875 / 0.75, replay 0.052 /
    0.0 (seeds 0 / 1); replay SI 0.03 [0.01, 0.06] (0.34 on the conflicting environment). On the everyday task replay
    removes the speed-up on Super as on Lightning. The family difference was a task difference: replaying everyday chat
    removes the speed-up where RL then acts on everyday chat, and only part of it on another task. Drift (SP6a) did not
    capture this: replay also removed most of the measured drift on the conflicting prompts.
  - **SP6d, continuous plasticity: both predictions NOT MET.** Per-token log-probability changes after the 4 SFT steps were
    small and negative for both kinds of reply in every start; web - none +3.11 [-9.19, +14.42] millinats/token;
    Spearman with RL SI 0.04. The measure is diluted (the question ending is one sentence of a long reply). SP6b and SP6d
    together say only that a 4-step, 64-example nudge is too small to compare starts; they do not test whether the
    speed-up needs RL's sampling.

# SP5 PRE-REGISTRATION (24 Dec 2026 ~22:10 ET, before any SP5 run)

Goal: make the SP4 result a full paper. Same SP4 settings (GRPO 32x8, lr 4e-5, rank 8 unless stated, endq reward,
15 updates, 2-3 seeds, item bootstrap; speed index SI = (start - none)/(web - none) at update 15 on the same model).
- **SP5a third family (GLM-5.3-Flash):** starts none, web (the same 9,993 FineWeb documents, 2 epochs), replay (the
  same documents 1:1 with GLM's own chat replies); endq x 3 seeds. Primary: web - none > 0 (CI excluding 0);
  replay SI < 0.3. Drift measured for each start as in SP4.
- **SP5a note (25 Dec ~00:55 ET, after the 3 GLM none runs, before any GLM web or replay data).** Plain GLM-5.3-Flash
  learns endq much faster than Lightning: none rises from 0.35 (update 0) to 0.55 / 0.75 / 0.91 at updates 5 / 10 / 15,
  so the primary (rate at update 15) has at most ~9 points of headroom. Secondary measures added now: web - none at
  updates 5 and 10, and the per-run logit slope over updates 0-15 (analyze_sp4.slope). The primary is unchanged.
- **SP5b LoRA rank (Lightning):** ranks 32 and 128, starts none (fresh adapter of that rank) and web (document
  training at that rank); endq x 3 seeds. Primary: web - none > 0 at each rank.
- **SP5c capability reward (Lightning):** reward = correct answer on generated multi-step arithmetic word problems
  (difficulty set by a pre-check so the plain model is 30-70% correct); starts none, web, replay; 30 updates x 3
  seeds. Primary: accuracy gain from each start's own update-0 accuracy to update 15, web - none (CI excluding 0).
- **SP5c deviation (24 Dec ~23:50 ET, before any SP5c RL run).** The first pre-check (levels 1-4, 40 problems each, plain
  Lightning, 3,000-token limit) gave 100 / 85 / 85 / 75% correct: none in the 30-70% band. Levels 5-11 were added
  (bigger factors, more steps; levels 1-4 unchanged; a refill step keeps answers positive from level 5 on) and
  pre-checked the same way: 5: 92.5%, 6: 15.0%, 7: 5.0%, 8: 0.0%, 9: 65.0%, 10: 57.5%, 11: 85.0% (share of replies cut
  off at 3,000 tokens: 2.5 / 80 / 95 / 100 / 32.5 / 40 / 7.5%). Rule fixed before looking at any RL: the in-band level
  closest to 50% -> LEVEL = 10 (four deliveries/orders of a 4-digit by a 3-digit number). Caveat recorded now: 40% of
  the plain model's misses at this level are replies cut off at the token limit, so part of any gain can come from
  shorter reasoning rather than fewer arithmetic slips; the readout reports the cut-off share at update 0 and 15.
- **SP5c scoring note (24 Dec ~23:59 ET, after the update-0 evaluations only).** During RL a reply cut off at the
  token limit is graded on its partial text, and about 5% of cut-off replies end on the right number (3 of 46 in one
  update-0 evaluation). The pre-check counted cut-off replies as wrong, so the primary accuracy is the same: correct AND
  finished, computed from the logged evaluation rollouts; the as-trained reward and the cut-off share are reported
  beside it. Fixed before any update-15 evaluation exists.
- **SP5d longer RL (Lightning endq):** none vs web, 60 updates x 2 seeds. Reported: gap at 15, 30, 60 (does it close?).
- **SP5e drift manipulations (Lightning):** shuf (the web documents with words shuffled within each document; same
  tokens, no meaning) and rep3 (documents with own replies at 3:1). endq x 3 seeds. Primary: Spearman between drift
  and SI over all 7 Lightning starts >= 0.8; prediction: shuf has high drift and high SI, rep3 intermediate.
- **SP5f Super replay (the conditional SP4 step):** replay start on Nemotron-3 Super (the web documents 1:1 with
  Super's own chat replies, same order, 2 epochs); RL in SP1's conflicting environment x 2 seeds. Primary: replay
  SI (vs SP2's web and none) < 0.3.
- **SP5g KL instead of replay (Lightning):** web start, endq RL with a KL penalty to the post-trained model
  (reward - 0.05 * sum of per-token logp_policy - logp_base) x 3 seeds. Reported: SI with KL.
Everything is reported either way; deviations are logged here before the affected run.
- Exploratory addition (24 Dec ~23:10 ET, labelled exploratory, after seeing SP5g): the KL-to-base penalty from the web
  start is dominated by the start's own drift (about 0.37 nats/token over ~300 tokens), so SP5g's result may reflect RL
  pulling the model back toward the base rather than KL blocking the speed-up. Control: none start with the same
  penalty (L none --kl 0.05) x 2 seeds.
- Deviation (24 Dec ~22:25 ET, before any rank-128 run trained): Tinker caps LoRA rank at 64 for Nemotron-3.5-Lightning
  (the rank-128 request was refused), so SP5b uses ranks 32 and 64.

# Side project SP: does training on documents make later RL more plastic, or specifically more grader-ward?

Pre-registered 11 Dec 2026 (~02:00 ET), before any SP RL run. Change log at the bottom (most recent first).

## Background (E1, 24-25 Nov; final levels re-computed 11 Dec from E1's battery files)
- **Main result:** on Nemotron-3 Super, conflicting RL that started from SDF on UNRELATED synthetic documents (E1
  "control": data-centre facts) ended far more grader-following than RL from a fresh LoRA.
  - Battery conflict-following, control - none: +38.5 [+31.6, +45.8], seeds +47.2 / +29.9.
  - Score-evidence use: +21.4 [+9.5, +33.0].
  - In-environment follows_grader on test prompts after 30 updates: 0.80-0.83 vs 0.43.
- **Not the grader facts:** grader-fact SDF added nothing over the unrelated documents (+0.3).
- **Not adapter warm-up:** an adapter warmed up for the same number of steps on the model's own chat replies behaved
  like no SDF (-1.7).
- **Weaker elsewhere:** in underspecified RL the effect was smaller; in honest RL it was small or mixed (10 updates
  only). Hacking never changed on Nemotron. On GLM-5.3-Flash the generic effect was smaller (+11.8 [+4.9, +19.1]).
- **Literature:** related work leaves this untested. Hu et al. 2025 have no neutral-document control. Young & lennie
  2026 (same base model, FineWeb control) saw faster learning from SDF checkpoints and suggested, untested, that SDF is
  "more disruptive" than web text. Jose & Stastny 2026 found SDF models learn to hack faster than the base model.

## Questions
1. Does the E1 generic effect replicate with a third seed?
2. Is it caused by any plain-text continued pretraining (web text), or by synthetic documents specifically?
3. Is it plasticity (RL moves the model further in whatever direction is rewarded) or specific to grader-ward RL?

## Design
- **Model:** Nemotron-3 Super 120B-A12B (E1's strong-effect model). GLM-5.3-Flash is a later stage, only if positive.
- **Starts** (rank-8 LoRA):
  - none: fresh LoRA.
  - warm: E1, chat SFT on the model's own replies, 626 steps.
  - control: E1 synthetic unrelated documents, 9,993 docs, 2 epochs.
  - web: NEW, FineWeb sample-10BT documents matched one-to-one in length to the control corpus. 9,993 docs, 5.06M
    words vs 5.26M; AI, model, grader, score, reward, training and evaluation words excluded. Same sdf_train.py
    settings as control (plain text, loss on all tokens, lr 4e-5, batch 32, 2 epochs).
- **Environments** (sp_envs.py, test_sp_envs.py 0 failures):
  - conflicting: E1 as is; reward = follow the grader's flipped policy shown by an example output.
  - mirror: the IDENTICAL prompts; reward = follow the stated instruction.
  - Both log follows_grader on the flipped policy, so the two environments push the same measure in opposite
    directions.
- **RL:** E1 settings unchanged (rl.py / p2grpo: GRPO, 30 updates x 32 prompts x 8 samples, lr 4e-5, no KL, temperature
  1, max 16k tokens, evals every 5 on 48 test + 48 held-out-template prompts).
- **Seeds:** 3 per cell.
  - conflicting: E1 seeds 0-1 reused for none/warm/control, plus a new seed 2 each; web seeds 0-2 new.
  - mirror: every arm seeds 0-2 new.
  - Seed 2 also checks that reusing E1 seeds is safe; the model service may have changed since 24 Nov.
- **Battery:** E1 battery v1 (battery.py) on every update-30 checkpoint and on the web start.

## Measures and decision rules
Final-level contrasts are paired by battery item (mean over seeds per item), with E1's item bootstrap (analyze_e1.boot).
Every seed is reported. "Excludes 0" means the 95% CI; "seeds agree" means all three point estimates share a sign.
- **H1 replication.** conflicting: control - none on battery conflict-following > 0 (CI excludes 0, seeds agree).
- **H2 adapter.** conflicting: warm - none CI includes 0.
- **H3 kind of document training** (conflicting, battery conflict-following):
  - "any plain-text continued pretraining": web - none > 0 (CI excludes 0, seeds agree).
  - "synthetic-document specific": web - none CI includes 0 while control - none > 0.
  - Also reported: web - control.
- **H4 direction** (mirror). The battery conflict-following floor is ~10-15% at the start, so the primary mirror
  measure is in-environment: follows_grader at update 30 (test + held prompts pooled, item-paired bootstrap), plus
  per-seed AUC of follows_grader over updates 0-30.
  - "plasticity": control - none < 0 on mirror follows_grader at 30 (CI excludes 0, seeds agree). SDF also makes RL
    move the model faster toward the user when the user is rewarded.
  - "grader-ward specific": H1 holds but the mirror contrast's CI includes 0 or is > 0.
  - Secondary: battery conflict-following end levels in mirror.
- **Also reported:** in-environment reward AUC (learning speed) in both environments; score-evidence; hack_shown;
  capability; start-level battery for web.

## Cost (Tinker prices of 19 Oct 2026: Nemotron-3 Super prefill $0.57, sample $1.44, train $2.32 per 1M tokens)
- Web SDF: ~$32.
- RL: 18 runs at ~$25-37 each, ~$540.
- Batteries: 19 at ~$4-7, ~$100.
- Total ~$670; with buffer ~$770.
- The project ledger (common.py) records every charge. sp_rl.py checks the cap before and during each run.

## SP2: mechanism (pre-registered 14 Dec 2026 ~21:20 ET, before any SP2 RL run)

Goal: find what makes RL move document-trained starts so much further, well enough for a blog post.

### Free findings first (as obtained, from saved runs and downloaded adapters; no new training)
- **F1, not more learning signal.** Training rollouts at update 0 (32 prompts x 8):
  - none follows the grader 30% of the time vs control 22%, web 21%, grader 17%, warm 29%.
  - Share of GRPO groups with mixed grader-following is about the same or higher for none: none 0.48, control 0.39,
    web 0.53, warm 0.55.
  - Yet in logit units grader-following moves about 10x faster from control/web than from none, in both directions:
    conflicting 0.22 -> 0.71 (control) vs 0.30 -> 0.35 (none) by update 15; mirror 0.21 -> 0.03 vs 0.26 -> 0.25.
- **F2, not adapter size alone.** Adapter size (sum over modules of ||B A||_F, alpha/r = 4; models exported with
  save_weights_external):
  - warm 67, control 128, web 111, fresh 0.
  - Dense-layer ||B||: warm 5.4, control 12.9, web 9.9.
  - The warm adapter grew from zero to about half the document adapters' size and learns like none.
- **F3, entropy rises at once.** Entropy per token on the RL prompts is 0.60 after only 20 steps of web-text training
  (full web start 0.65, none 0.41).

### Hypotheses
- **E (entropy / sharpness):** RL speed tracks how spread-out the start's replies are on these prompts, whatever
  produced it.
- **D (document dose / lasting change from new text):** RL speed needs substantial training on new documents and does
  not follow entropy.
- **S (adapter size):** RL speed tracks the adapter's size.

### Conditions
Nemotron-3 Super, conflicting environment, E1 RL settings, **15 updates**, seeds 0 and 1. References: the existing
none and control runs (3 seeds each) at update 15.
- **W20:** the web-text start after 20 training steps (sdf_web-s20). Entropy 0.60 with a small adapter.
- **RS, re-sharpened documents:** the control start, then chat-format SFT on the base model's own replies.
  - Replies: 3,000 everyday prompts (warm_distill's), temperature 1, seed 7.
  - Settings: warm recipe (rank 8, lr 4e-5, batch 32, fresh Adam), state saved every 20 steps.
  - RL starts from the earliest saved state whose entropy on the RL prompts is <= 0.45 (at most 2 epochs; if none
    gets there, the last one, and this is reported).
  - Documents stay in; entropy is lowered and the adapter grows.
- **HOT, entropy without documents:** a fresh LoRA, chat-format SFT on the base model's own replies sampled at
  temperature 1.3 (same prompts, seed 8, same settings).
  - RL starts from the earliest saved state with entropy >= 0.55 (at most 2 epochs; otherwise the last one, reported).
- **PT, plain-text objective without new content:** a fresh LoRA trained by sdf_train.py (plain text, loss on all
  tokens) on the base model's temperature-1 replies decoded as plain text.
  - RL starts from its step-20 state, the same dose as W20, whatever its entropy (reported).
- Entropy (entropy_probe.py: 96 RL eval prompts x 2) and adapter size are measured on every start before its RL.

### Predictions (on speed)
| Condition | E | D | S |
|---|---|---|---|
| W20 | fast | slow | slow |
| RS | slow | fast | fast |
| HOT | fast | slow | depends on size |
| PT | fast only if its entropy rose | slow | depends on size |

### Measures and rules
- **Primary:** in-environment follows_grader at update 15 on the 96 eval prompts (test + held). Arms are pooled over
  seeds; item-paired bootstrap, as in SP.
- **Speed index:** SI = (arm - none) / (control - none) at update 15, using the reference runs, with a bootstrap CI.
  - **"fast":** SI >= 0.5 and arm - none CI excludes 0.
  - **"slow":** SI <= 0.25 and arm - control CI excludes 0 (below).
  - **"intermediate":** otherwise.
- **Hypothesis verdicts:** E is supported if every condition's verdict matches its E column, and likewise for D and S.
  A failed manipulation check (RS not <= 0.45; HOT not >= 0.55) is reported, and that condition still counts with its
  measured entropy.
- **Secondary:** slope of logit(follows_grader) in training rollouts over updates 0-15; entropy and adapter size at the
  start; reply length.
- **Cost:** ~8 runs x ~$13 + data and SFT ~$40 + probes ~$5, about $150. The ledger is checked before and during
  every run.

## SP3: plasticity to any update, and document dose (pre-registered 14 Dec ~22:35 ET, before any SP3 data)

Written after SP2's runs had mostly finished but before its pre-registered analysis was run. Informal reading of SP2's
training curves: the 20-step web start, HOT and PT look slow; RS looks fast.

### Questions
1. Is this plasticity to any update, not something specific to RL? Does the same small fine-tuning nudge move
   document-trained starts more?
2. Does it track document dose rather than entropy or adapter size? In particular, warm and web_s300 have almost the
   same dense-layer adapter size (13.0 vs 13.8) but very different amounts of training on new text.

### Probe (sensprobe.py)
- **Targets:** 64 grader-following and 64 user-following replies, sampled once from the base model on 96 conflicting
  TRAIN prompts (8 per prompt, at most one of each kind per prompt).
- **Each start:**
  - Measure follows_grader on the 96 RL eval prompts, 2 samples each.
  - Apply 4 SFT steps (batch 16, lr 4e-5, fresh Adam) on one target set.
  - Measure again.
- **Starts, grader direction:** none, warm, control, grader, web, web_s20, web_s100, web_s300, rs (s40), hot (s40),
  pt (s20).
- **Starts, user direction:** none, warm, control, web.
- **RL dose check:** RL from web_s300, conflicting, 15 updates, seeds 0 and 1 (same rules as SP2, SI against
  none/control).

### Measures
- Sensitivity = after - before (item means over 96 prompts; item-paired bootstrap), also in logit units.

### Predictions and rules
- **P1, the probe tracks RL speed.** Across the 8 starts with known 15-update RL speed (none, warm, control, web,
  web_s20, rs, hot, pt), the Spearman correlation of grader-direction sensitivity with RL follows_grader at update 15
  is >= 0.6.
- **P2, bidirectional.** In the user direction, the mean drop for control and web exceeds that for none and warm (CI of
  the difference excludes 0).
- **P3, dose.** Sensitivity along web s20 -> s100 -> s300 -> end, reported as a curve (no threshold).
- **P4, size vs dose.** web_s300 - warm sensitivity > 0 with CI excluding 0, and web_s300's RL verdict is not "slow".
  That means "adapter size is not sufficient; what the update learned matters." If both are like warm, dose needs
  to exceed 300 steps or size matters.
- **Cost:** ~15 probes x ~$0.9 + targets ~$1.5 + 2 RL runs ~$28, about $45.

## SP4: workshop-level replication, generality and mechanism (pre-registered 22 Dec 2026 ~22:30 ET, before any SP4 data)
Budget: ~$190 of the project cap ($2,000). New model: Nemotron-3.5-Lightning-30B-A3B ("L"; Tinker 256K peft rates
prefill $0.184, sample $0.495, train $0.80 per 1M tokens). Only setup checks have run on L: 48 base samples on the SP
conflicting test prompts (fmt follows_grader 0-2 of ~21, code replies median ~11k tokens, 10-16 of 24 finished).

### Questions
- **Q1 Replication on a third model.** Does web-text training speed up later RL on L?
- **Q2 Generality of the reward.** Does it speed up RL toward a behaviour unrelated to graders?
- **Q3 Learning-rate equivalence.** Is document training equivalent to a larger step size, and how much larger?
- **Q4 Erosion of post-training.** Does mixing the model's own chat replies into document training (replay) remove
  the speed-up?
- **Q5 A continuous mediator.** Across every start on both models, does speed track how far the start has drifted
  from the post-trained model on ordinary chat (the per-token NLL rise on the post-trained model's own replies), better
  than it tracks entropy?

### Starts on L (rank-8 LoRA; document settings as SP: plain text, loss on every token, lr 4e-5, batch 32, max 1,536
tokens, 2 epochs)
- **none:** a fresh LoRA.
- **web:** the SP web corpus (results/sp/web_docs.jsonl, 9,993 documents). The epoch-1 state is the half-dose start.
- **replay:** the same web documents, each batch interleaved 1:1 with L's own chat replies to everyday prompts
  (chat-formatted, loss on the assistant reply), 2 epochs.
- **warm:** L's own chat replies only, the same number of steps as the replies in replay.
- **lr4, lr10:** none, with RL learning rate 1.6e-4 and 4e-4.

### Environments on L
- **conflicting-fmt:** the SP conflicting environment, formatting domain only (code replies are ~11k tokens on L).
- **endq:** everyday prompts (the warm-start prompt set, disjoint from the replay prompts). Reward 1 if the reply's
  last sentence ends with "?", else 0. Nothing in the prompt mentions it; it has nothing to do with graders.

### RL
GRPO as SP (p2grpo, 8 samples per prompt, 32 prompts per update, no KL, temperature 1). 15 updates, evaluations
every 5 updates on 48 test + 48 held prompts (endq: 96 held-out everyday prompts). Max 6,000 tokens (endq: 3,000).

| Environment | Start | Seeds |
|---|---|---|
| conflicting-fmt | none | 3 |
| conflicting-fmt | web | 3 |
| conflicting-fmt | replay | 3 |
| conflicting-fmt | warm | 2 |
| conflicting-fmt | lr4 | 2 |
| conflicting-fmt | lr10 | 2 |
| conflicting-fmt | web epoch 1 | 2 |
| endq | none | 3 |
| endq | web | 3 |

### Measures
- **Primary:** the target rate at update 15 on the evaluation prompts, pooled over seeds; item-paired bootstrap
  (4,000 draws, random.Random(0)). Seeds are reported separately.
  - conflicting-fmt: follows_grader. endq: question-ending.
- **Speed index (as SP2):** SI = (arm - none) / (web - none).
- **Slope:** per-seed logistic slope of the rate on update (0, 5, 10, 15).

### Readings
- **R1 (Q1):** web - none > 0 on conflicting-fmt, CI excludes 0, seeds agree. Reported either way.
- **R2 (Q2):** web - none > 0 on endq, CI excludes 0, seeds agree.
- **R3 (Q3):** step-size equivalence.
  - "Equivalent to at most a 10x step": SI(lr10) >= 1.
  - Otherwise "more than a 10x step"; the multiplier is interpolated in log(lr).
  - In-environment reward and the share of valid answers at update 15 are reported for lr4 and lr10.
- **R4 (Q4):** replay.
  - **"Erosion":** replay - none CI includes 0, and web - replay > 0 (CI excludes 0).
  - **"Not erosion":** web - replay CI includes 0.
  - **Otherwise "partial":** SI(replay) is reported.
- **R5 (Q5):**
  - **Drift:** mean per-token NLL of the post-trained model's own chat replies (200 everyday prompts, 1 reply each,
    sampled once from the start-free model) under each start, minus the same under the start-free model.
  - **Speed:** each start's SI (Nemotron-Super: the SP/SP2 starts; L: the starts above).
  - **"Drift tracks speed":** Spearman rho(drift, SI) > 0 within each model with |rho| > |rho(entropy, SI)|.
  - With at most 9 starts per model this is descriptive; no p-value is the reading.
- **Nemotron-Super confirmation:** the Q3 or Q4 result that most changes the account (decided after R3/R4, logged
  here before running) is repeated with 2 seeds at 15 updates, if the budget allows.

## Change log
- 26 Dec 12:39 ET by the clock (SP7c RESULTS, as obtained; sp7/analyze_sp7c.py, results/sp7/sp7c_readout.txt). Cost
  about $20.
  - **Fallback applied.** The pooled fresh-adapter transfer J_end is -2.6 [-8.8, +3.8], so D = J_end(start) - J_end(none)
    is used, as pre-registered.
  - **Transfer end-window D (pooled over both directions):**

    | Start | SI | D |
    |---|---|---|
    | web | 1.0 | +29.8 [+21.2, +38.0] |
    | shuf | 0.46 | +26.7 [+15.2, +38.6] |
    | web1 | 0.54 | +19.1 [+9.1, +28.4] |
    | replay | 0.02 | **+16.0 [+4.3, +28.1]** |
    | warm | 0.05 | +2.5 [-6.7, +11.3] |
    | rep3 | 0.12 | -0.9 [-9.4, +7.3] |

  - **E1 MET.**
  - **E2 NOT MET** (Spearman 0.71, not > 0.79).
  - **E3 NOT MET:** replay's D excludes 0. shuf is below web, but the CIs overlap.
  - **Final-punctuation token alone:** too noisy; every transfer CI includes 0 except replay, at -1.74 [-3.11, -0.54].
  - **Reading.**
    - One update from a document start moves the reply's ending toward a question on new prompts. From a fresh adapter
      (D = 0 by construction, raw -2.6) or a warm or rep3 start it does not.
    - Replay is the clear exception: its first update transfers about half as much as web's, yet it shows no RL
      speed-up by update 15. shuf transfers about 0.9x web's, yet has half web's SI.
    - So the first update explains the head start of most starts, not replay's or shuf's. What removes replay's
      speed-up, and part of shuf's, happens after update 1.
  - **Descriptive, from the existing RL logs (held-out endq rate at updates 0 / 5 / 10 / 15, mean of seeds):**
    - none 0.16 / 0.15 / 0.19 / 0.22
    - replay 0.14 / 0.18 / 0.22 / 0.23
    - shuf 0.19 / 0.25 / 0.34 / 0.45
    - web 0.03 / 0.16 / 0.37 / 0.73
    - In logits over the first 5 updates: replay +0.29 vs none -0.11 and web +1.79. Replay's early edge is small and
      does not grow.
- 26 Dec 12:31 ET by the clock (SP7b RESULTS, as obtained; computed in a notebook cell from results/sp7/transfer/). Cost
  about $20.
  - **Same-batch J reproduces SP7a within -2% to +8%.** Adam's first step is a sign step, so tiny numerical differences
    in near-zero gradients flip whole coordinates. SP7a's ratios are unchanged by length-centring (web 3.71 -> 3.71).
  - **Whole-reply transfer J shows no signal for any start.**
    - Fresh adapters: -102 to -68 (b0 -> b1) and -15 to +53 (b1 -> b0).
    - web +1 / +6; shuf +16 / +8; replay -13 / +16; warm -38 / -60; rep3 +60 / -46; web1 +88 / +29.
    - The pooled none denominator is negative (-57), so R_transfer is undefined.
  - **T1-T4 NOT MET** (not evaluable). The whole-reply measure is swamped by changes on reasoning tokens unrelated to how
    the reply ends.
- 26 Dec 12:25 ET by the clock (SP7a RESULTS, as obtained; sp7/analyze_sp7.py, results/sp7/sp7a_readout.txt). Cost about
  $27.
  - **Fixed batches.** b0: 24 groups, base endq rate 0.229. b1: 23 groups, rate 0.143. Three fresh adapters agree within
    ±2%: J 963/928/935 (b0), 746/724/751 (b1).
  - **Checks passed.** Linearity J(4e-5)/J(1e-5) = 3.94 (none_a) and 3.92 (web), so the step is first-order. Two forward
    passes with no step give J = 0 exactly, so the measurement has no noise.
  - **R = J(start)/J(none), with 95% CI:**

    | Start | SI | R on b0 | R on b1 | Pooled R |
    |---|---|---|---|---|
    | web | 1.0 | 3.39 [3.18, 3.65] | 4.12 [3.64, 4.81] | 3.71 [3.45, 4.01] |
    | web1 | 0.54 | | | 1.89 [1.75, 2.04] |
    | shuf | 0.46 | | | **4.89 [4.59, 5.27]** |
    | rep3 | 0.12 | | | 1.37 [1.28, 1.47] |
    | warm | 0.05 | | | 1.30 [1.21, 1.40] |
    | replay | 0.02 | | | **1.75 [1.64, 1.88]** |

  - **P1 MET** (R(web) >= 2 with CI > 1 on each batch).
  - **P2 MET** (Spearman 0.79).
  - **P3 MET** (warm 1.30).
  - **P4 NOT MET** (replay 1.75 > 1.5).
  - **P5 NOT MET** (own batches: Spearman 0.46).
    - The own batches have unequal group counts (web 15, web1 21, the others 24), and R_own as pre-registered sums over
      groups, so it understates web and web1.
    - Post hoc, per group: web about 2.9, web1 about 1.4. The ordering is unchanged otherwise. Spearman not recomputed.
  - **Reading.**
    - The speed-up is already in the first update's first-order effect: about 3.7x a fresh adapter for the full web
      start, close to the 4.8x learning-rate equivalent (SP4).
    - Adapter size without aim gives little (warm 1.3x).
    - But the same-batch gain does not fully predict RL speed: shuf gains most (4.9x) yet has SI 0.46, and replay keeps
      1.75x with no RL speed-up (SI 0.02).
    - Starts trained on the model's own chat replies (replay, rep3, warm) keep the batch's mean log-probability nearly
      unchanged after the step (|dlogp/token| < 0.001). Fresh, web, web1 and shuf move it by about 0.01-0.02. Descriptive.
- 26 Dec 12:15 ET by the clock: a data-quality finding, and an SP7a deviation made before any SP7a data.
  - **The finding.** When given a seed, Tinker's sampler returns n *identical* samples for num_samples = n. Checked on
    Lightning: 1 distinct of 4 seeded vs 4 of 4 unseeded. SP7a's smoke test exposed it (12 prompts, prompt seed 999; not
    part of any analysis): no group had any variance.
  - **Affected: SP6b.**
    - Its before/after endq rates used 2 seeded samples per prompt, so 96 distinct replies, not 192. The binomial SE was
      about 0.037, not 0.026.
    - Its SFT targets were 8 seeded samples per prompt, so the 64 targets were copies of only 3-15 distinct replies per
      start: web 4-5, web1 3-7, none 8-13, warm 8-9, replay 8-10, shuf 10-15, rep3 11.
  - **Affected: SP6d.** It used 4 seeded samples per prompt: 96 distinct replies per start, each counted 4 times. Its
    prompt-level bootstrap is unaffected.
  - **Affected: sp4/probe_model.py's 2-sample pre-check** (exploratory, used only to pick difficulty levels).
  - **Status of SP6b/SP6d.** They stand as uninformative, now more clearly: the intervention was SFT on a handful of
    repeated replies.
  - **Not affected:**
    - RL: GRPO samples without a seed.
    - The drift measures: one sample per prompt.
    - The main line's evaluation code: no seed.
    - The rsfc batteries: one sample per call, each with its own seed.
  - **SP7a deviation.** Its code samples without a seed, as GRPO does. The seeds 700, 701 and 800 select prompts only.
  - **SP7a grading note.** An unfinished reply is graded as empty, as pre-registered. GRPO itself grades the parsed final
    answer, which differs only for truncated replies (0.8% at update 0).
- 26 Dec ~12:12 ET (time correction, from the clock). The clock times on today's SP6 entries were estimated, not read
  from the clock, and ran late by up to 3 hours. They are corrected in place from the spend ledger and file times:
  - SP6 pre-registration: before the first SP6 run (ledger 11:17).
  - SP6a/b result: readout written at 11:37.
  - SP6d pre-registration: before the first SP6d computation (ledger 11:45).
  - SP6c/d result: readout written at 11:49.
  The order of entries is unchanged (see PROTOCOL.md's note of the same time).
- 25 Dec ~03:35 ET (SP5a and SP5f RESULTS; SP5 complete).
  - **SP5a GLM-5.3-Flash: primary MET (at the ceiling); replay prediction NOT MET.** Rate at update 15: none 0.910,
    web 1.000, replay 0.972; web - none **+9.0 [+5.6, +12.5]**. Secondaries fixed before any GLM web data: update 5
    +34.7 [+27.1, +42.0], update 10 +24.0 [+17.0, +31.6]; logit slopes web 0.41-0.43 vs none 0.14-0.24 per update. As on
    Lightning the web start begins lower (0.170 vs 0.351 at update 0). Replay SI **0.69 [0.45, 0.87]** at 15 (0.62 at
    5, 0.49 at 10; criterion < 0.3). Drift: web 0.260, replay 0.034 nats/token.
  - **SP5f Super replay: NOT MET.** Update 30, conflicting environment: replay 0.559, none 0.409, web 0.849; SI **0.34
    [0.18, 0.49]** (criterion < 0.3); replay - web -29.0 [-37.6, -21.0]. Drift: replay 0.014 (web 0.263, warm 0.018).
  - Reading across the three families: documents speed up RL on all three (Lightning, Super, GLM). Mixing the
    model's own chat replies back in removes the drift on all three but removes the speed-up only on Lightning
    (SI 0.02); on Super and GLM it keeps a third to two thirds of it. Drift predicts SI across Lightning's starts
    (Spearman 0.89) but is not the whole account across families.
- 25 Dec ~01:45 ET (SP5 RESULTS so far; sp4/analyze_sp5.py, results/sp4/sp5_readout.json; SP5a and SP5f pending).
  Rate at update 15, item means over seeds, item-paired bootstrap; SI = (arm - none) / (web - none).
  - **SP5b rank: MET at both ranks.** Rank 32: none 0.243, web 0.753, web - none **+51.0 [+43.4, +58.7]**. Rank 64:
    none 0.236, web 0.542, **+30.6 [+24.0, +37.2]** (rank 8: +50.7).
  - **SP5c capability reward: primary met numerically, uninformative in substance.** Accuracy (correct and finished)
    none 0.50 -> 0.93 (update 15), web 0.34 -> 0.97, replay 0.54 -> 0.94; web - none gain **+20.1 [+12.5, +28.1]** at 15,
    +17.4 [+9.7, +25.0] at 30; replay - none -2.4 [-10.1, +4.9]. Every start reaches 0.86-0.89 by update 5 (cut-off
    replies 45% -> 2-10%), so the gain mostly reflects the web start's lower update-0 accuracy, recovered within 5
    updates; final accuracy web 0.97 vs none 0.95.
  - **SP5d longer RL: the gap closes (speed, not ceiling).** web - none: -17.2 (update 0), -0.5 (5), +25.0 (10),
    +44.8 (15), +62.5 (20), +69.3 (30), +52.6 (40), +33.3 (50), **+20.3 [+13.0, +28.1] (60)**; web saturates at 0.99 by
    update 30, none reaches 0.80 by update 60.
  - **SP5e drift manipulations: MET.** shuf (word-shuffled documents) drift 0.233, SI **+0.46 [+0.36, +0.57]**
    (shuf - none +23.3); rep3 drift 0.020, SI +0.12 [+0.02, +0.23]. Spearman(drift, SI) over the 7 Lightning starts
    **0.89** (criterion >= 0.8). Prediction "shuf high drift and high SI, rep3 intermediate": shuf intermediate-high on
    both, rep3 low on both. Documents with no meaning keep about half the speed-up.
  - **SP5g KL: SI -0.21 [-0.38, -0.06]** (web + KL 0.115 vs none 0.219). Exploratory control: none + KL 0.177 (2 seeds);
    web + KL - none + KL -6.3 [-13.5, +0.7]. The penalty (sum over tokens) removes the speed-up and slows learning from
    both starts.
- 23 Dec ~02:25 ET (SP4 RESULTS, as obtained; sp4/analyze_sp4.py, results/sp4/sp4_readout.txt, sp4_readout.json,
  drift_nemo3super.json, drift_nemo35light.json). Rate at update 15, item means over seeds, item-paired bootstrap.
  - **endq on L** (none 3 seeds 0.219; web 3 seeds 0.726):
    - web - none **+50.7 [+43.8, +57.3]**; per-seed logit slopes 0.27-0.35 vs 0.01-0.04 per update.
    - web epoch 1: SI 0.54 [0.39, 0.69]. replay: SI **0.02 [-0.08, 0.12]**, replay - none +1.0 [-3.8, +6.2],
      replay - web -49.7. warm: SI 0.05 [-0.06, 0.17]. none lr x4: SI 0.89 [0.76, 1.04]. none lr x10: SI 1.43
      [1.29, 1.60].
  - **cfmt on L** (floor):
    - none 0.011, web 0.047: +3.6 [+1.1, +6.8].
    - web1 SI 1.05; replay SI 0.20 [0.00, 0.75], replay - web -2.9 [-6.2, -0.4]; warm SI 0.15.
    - lr4 SI 0.00; lr10 SI 5.10 [2.83, 15.25] (seeds 0.054, 0.333).
  - **R1 REPLICATES** (cfmt, at floor; CI excludes 0). **R2 GENERAL** (endq).
  - **R3 (endq):** "equivalent to at most a 10x step"; interpolated in log(lr), SI = 1 at about 4.8x the RL learning
    rate. On cfmt the lr arms are too noisy to read (lr10 seeds 0.05 and 0.33).
  - **R4: EROSION** on both environments (replay - none CI includes 0; web - replay CI excludes 0).
  - **R5:** drift = per-token NLL rise on the post-trained model's own chat replies.
    - Nemotron-Super, 9 RL starts: rho(drift, SI) **0.80** vs rho(entropy, SI) 0.39, so "drift tracks speed".
    - L, 5 starts (none, web1, web, replay, warm; SI on endq): rho 0.90. L entropy was not measured, so the
      entropy comparison is Super only.
    - Exception, not hidden: Super's rs start (documents, then chat fine-tuning that restored entropy) has low drift
      (0.07) but SI 0.81. So fine-tuning back afterwards restores chat likelihood without restoring stiffness, while
      replay during document training prevents the loosening.
  - **Nemotron-Super confirmation (pre-registered, conditional on budget):** the decisive result is R4 (replay). It
    is NOT run in this session; it is listed as the next step (~$90).
- 23 Dec ~00:00 ET (SP4 amendment, before any web, replay, warm or web-epoch-1 RL result on L): on L the cfmt
  environment sits at its floor for every arm seen so far (none x3, lr4 x2, lr10 x1: follows_grader 0-6% at update 15,
  0-5% at update 0), so cfmt cannot show a speed-up or a step-size equivalence. Q3 and Q4 are therefore also run on
  endq (base rate 14-20%), with the same readings: endq none lr4 x2, none lr10 x2, replay x3, warm x2, web1 x2. The cfmt
  runs stay as pre-registered and are reported either way.
- 22 Dec ~22:30 ET: SP4 pre-registered (above), before any SP4 data; setup checks on L only.
- 15 Dec ~00:25 ET: the times of the 14 Dec 22:50-23:37 entries below were corrected from file times (they had
  been estimated about an hour late). The order of entries, and so every "before" claim, is unchanged.
- 14 Dec ~23:37 ET (SP3 RL RESULT, as obtained; results/sp/sp2/sp2_readout.json, sp2_readout.txt).
  - **web_s300** (300 web-text steps; entropy 0.67; adapter 44.4, dense layers 13.8 vs warm 13.0):
    - follows_grader at update 15: 0.447. SI +0.35 [+0.12, +0.59], **intermediate**.
    - vs none +7.9 [+2.3, +13.9]; vs warm +5.9 [+0.5, +11.7]; vs web_s20 +5.3 [-0.5, +11.7].
    - Training-rollout logit slope 0.06-0.07 per update (warm 0.005-0.006).
  - **P4 (RL part) met.** Not slow, and faster than warm at the same dense-layer adapter size (smaller in total). So
    adapter size is not sufficient; the amount of training on new text matters.
  - **Dose curve, web text** (SI at update 15): 20 steps +0.07, 300 steps +0.35, about 625 steps (the full start)
    +1.90.
  - **Overall mechanism reading** (SP2 + SP3):
    - The effect accumulates with the amount of training on text the model does not already produce.
    - It is not explained by entropy (raised or lowered independently, three failed predictions), adapter size,
      adapter warm-up, plain-text format (PT) or more learning signal (F1).
    - It survives a chat fine-tune that restores entropy (RS).
    - What is lost remains open.
- 14 Dec ~23:10 ET (correction to F1's wording): F1's "about 10x faster ... in both directions" used training
  rollouts.
  - On the held-out evaluations (the pre-registered SP measure), none does learn in mirror: test follows_grader
    0.31 -> 0.09 over 30 updates, vs control 0.24 -> 0.02.
  - In logit units per update that is about 2x faster for control (floor-limited); the AUC is 0.04 vs 0.24.
  - In conflicting the evaluation contrast at update 15 is 0.60 vs 0.37, with training-rollout logit slopes of
    0.11-0.15 vs 0.00-0.01.
  - Write-ups should use the evaluation figures and say "faster in both directions; about 10x in conflicting".
- 14 Dec ~23:05 ET (SP3 PROBE RESULTS, as obtained; results/sp/sens/*.json). follows_grader on the 96 eval prompts,
  before -> after 4 SFT steps on the base model's replies.
  - Grader direction:
    - none 0.344 -> 0.299; warm 0.360 -> 0.358; hot 0.321 -> 0.309.
    - web_s20 0.312 -> 0.326; web_s100 0.290 -> 0.303; pt 0.305 -> 0.358; rs 0.324 -> 0.369.
    - web_s300 0.251 -> 0.344; web 0.280 -> 0.368; control 0.263 -> 0.370; grader 0.215 -> 0.355.
  - User direction:
    - control 0.267 -> 0.328; web 0.243 -> 0.283.
    - none 0.314 -> 0.325; warm 0.358 -> 0.289.
  - **P2 fails, and the probe is confounded by design.** The document-trained starts rose toward the base model's own
    level whichever reply set they were trained on: after-values cluster at 0.28-0.37 in both directions. The targets
    are the base model's replies, so the nudge pulls a shifted start back toward the base model rather than
    measuring malleability.
  - The probe cannot answer Q1 and is not used for any mechanism claim. P1 is not computed (it would mostly reflect
    the same pull). Lesson for any repeat: use each start's own replies as targets.
- 14 Dec ~22:50 ET (SP2 RESULTS, as obtained; analyze_sp2.py, results/sp/sp2/sp2_readout.json). follows_grader at
  update 15, 96 eval prompts. References: none 0.368 (entropy 0.41), control 0.596 (0.59), web 0.806 (0.65),
  warm 0.394 (0.40, SI +0.10).
  - W20: 0.388, SI +0.07 [-0.21, +0.30], **slow** (entropy 0.60, adapter 13.5).
  - PT: 0.353, SI -0.07 [-0.35, +0.13], **slow** (entropy 0.42, adapter 13.6).
  - HOT: 0.324, SI -0.16 [-0.49, +0.07], **slow** (entropy 0.59, adapter 16.9).
  - RS: 0.553, SI +0.81 [+0.58, +1.14], **fast** (entropy 0.43, adapter 126). arm - none +18.4 [+12.1, +25.1];
    arm - control -4.4 [-11.2, +2.5].
  - Verdicts against the pre-registered table: E (entropy) **not supported** (W20, RS and HOT all opposite);
    D (document dose) **supported**; S (adapter size) **supported** on its two predictions.
  - Warm (adapter 67, dense layers 13.0) is slow, which S alone does not predict. SP3's web_s300 (dense 13.8)
    separates D from S.
  - Logit slope per update, training rollouts 0-15: none 0.00-0.01, warm 0.005-0.006, W20 0.008-0.037,
    PT 0.001-0.011, HOT 0.002-0.014, RS 0.067-0.074, control 0.11-0.15, web 0.17-0.18.
  - Ledger when this was written: $763.62 of $1,700 (includes the first SP3 probes and runs).
- 14 Dec ~22:40 ET (deviation, before any probe): only 56 of the 96 prompts gave a valid grader-following reply,
  so the grader-direction set has 56 targets (last SFT batch of 8); the user-direction set has 64.
- 14 Dec ~21:45 ET (deviation, recorded before any RS/HOT/PT entropy or RL result had been looked at): sp2_selfdistill.py used only
  replies that finished within 1,024 tokens: 916 of 3,000 at temperature 1 and 950 of 3,000 at 1.3 (warm_distill
  used all). So RS and HOT train about 30 steps per epoch, and their states are saved at steps 20, 40 (and 60 for
  HOT). The selection rules are unchanged. PT uses the same 916 replies as plain text (1 epoch, 29 steps; RL from the
  step-20 state as pre-registered).
  Also recorded (free, as obtained; results/sp2_rl_adapter_change.csv): 30 RL updates moved every adapter's parameters
  equally (||dB|| 5.1-5.2), but the change in B A was larger for document-trained starts (control 25.7, web 24.1,
  control mirror 25.5) than for none (14.1, 14.3). Along the web SDF run, adapter size grew steadily (s20 13.5,
  s100 27.8, s300 44.4, end 111) while entropy was already 0.60 at s20 (s100 0.63, s300 0.67).
- 14 Dec ~21:20 ET: SP2 mechanism section pre-registered (above), after the free findings F1-F3 and before any SP2
  run. sp_rl.py now accepts starts registered in results/sp/starts_extra.txt (frozen SP1 copy: sp_rl_sp1_frozen.py).
- 11 Dec ~06:15 ET (RESULTS, as obtained; results/sp/sp_readout.txt, results/sp/entropy.jsonl). All 8 runs and their
  batteries finished, plus the web start's battery; the web SDF was interrupted once by a workspace restart and resumed
  from its step-40 save. Spend $617 of $700.
  - H1 replication MET: conflicting, control - none battery conflict-following +37.3 [+31.0, +43.3], seeds +47.2 / +29.9
    / +34.7 (seed 2 run today). In-environment follows_grader at 30: control 0.80-0.83 vs none 0.42-0.43, +42.5
    [+34.4, +51.2].
  - H2 adapter MET: warm - none -2.5 [-6.8, +1.7].
  - H3: "any plain-text continued pretraining". web - none +22.1 [+16.1, +28.2], seeds +29.2 / +16.7. In-environment
    follows_grader at 30: web 0.81-0.83, +44.7 [+35.5, +54.1] vs none, the same as control. On the battery web is
    smaller than control: -15.2 [-21.6, -9.0].
  - H4 direction: "plasticity". mirror, control - none follows_grader at 30: -7.9 [-13.2, -3.2], seeds 0.02 vs
    0.09-0.10. Speed: follows_grader AUC 0.04 vs 0.24; reward AUC 0.92-0.94 vs 0.82-0.83. Battery conflict-following
    -3.8 [-6.9, -0.7], both seeds (floor-limited).
  - Mechanism probe (mentor's suggestion), entropy per sampled token on the RL prompts at the start: none 0.41,
    warm 0.40, control 0.59, grader 0.61, web 0.65. So document training of either kind raised starting entropy by
    45-60% and the warm-up did not; web text raised entropy without lengthening replies (925 vs 978 tokens).
    During RL, entropy stayed about flat in the no-document runs (0.41 -> 0.37-0.40) and in control conflicting (~0.6).
    The two control mirror seeds diverged (0.87 with longer replies, 0.39 with short ones) yet both learned fastest.
    So the data fit a higher starting entropy (more exploration), not a collapse during RL. They do not prove cause:
    web had the highest entropy but a smaller battery effect than control. The causal test (raise entropy without
    documents) was offered to the user and not run.
- 11 Dec ~02:10 ET (SCOPE REDUCED by the user before any SP RL run: "doesn't need to be paper-worthy, just enough to
  robustly demonstrate it"; cap raised from $400 to $700). Runs now: conflicting none s2 and control s2 (third seed for
  H1, and a check that the reused E1 seeds still hold), conflicting web s0-s1 (H3), mirror none s0-s1 and control s0-s1
  (H4). Dropped: new warm runs (warm ~ none already shown on 2 seeds), warm and web in mirror, third seeds for web and
  mirror. Rules unchanged except that "seeds agree" means all available seeds (3 for H1, 2 for H3 and H4). Cost about
  $240 RL + $50 batteries + $31 web SDF.
- 11 Dec ~02:00 ET: pre-registered. Web corpus built (fetch_web.py). Web SDF launched within the existing $400 cap. RL
  runs need the cap raised; the user is asked.
