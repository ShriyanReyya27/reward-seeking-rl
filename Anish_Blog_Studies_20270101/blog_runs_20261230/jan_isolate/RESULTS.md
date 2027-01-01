# Reusing a document-trained LoRA changed subsequent learning

**1 January 2027 • SmolLM2-135M-Instruct • 8 paired schedules • 96 main runs + 16 repeated controls + 16 rate interventions**

The clearest result comes from two copies that gave exactly the same answers before RL. Keeping the learned LoRA factors produced a **+0.143 percentage point** advantage over merging the factors into the base and starting a new adapter. Every schedule favored reuse. Full-weight training throughout produced a small disadvantage from the same web text. This identifies a contribution of adapter reuse on the local test. The much larger free-response effects on GLM and Nemotron still need their own full-weight controls.

The training data here were real FineWeb excerpts used as an unrelated-document control in the SDF project. The word task measures the response of a policy to RL. We did not train or measure reward hacking in this experiment.

![Document effects across matched training comparisons](effects.png)

## What the model actually learned

The model saw a word and a key assigning four categories to the letters A–D. For example a musical instrument could be assigned to C. Each update increased the probability of the correct letter for eight training words. We held out 48 words and an instruction template. The optimizer used the exact expectation over the four allowed letters. There is no sampling noise, answer-parser failure or length advantage. The policy retains its natural preference among those letters. This is a restricted policy-gradient experiment, distinct from free-form chat RL.

We evaluated at steps 0, 1, 5, 10 and 15. Average reward is the trapezoid over 0, 5, 10 and 15 divided by 15. Average gain subtracts the arm's own initial reward. Step 1 is a separate diagnostic. A point means a percentage point of expected correctness. Top-choice accuracy asks a different question, whether the highest-probability letter is correct.

## Evidence for each explanation

| What changes? | Arms | Δ average reward | Δ average gain [95% interval] | Positive pairs |
|---|---|---:|---:|---:|
| Unrelated web text with the original reuse recipe | D−A | +0.077 | +0.093 [+0.066, +0.122] | 8/8 |
| Keep factors versus reset at identical weights | D−C | +0.143 | +0.143 [+0.093, +0.190] | 8/8 |
| Web text after merging and resetting | C−A | −0.066 | −0.050 [−0.084, −0.019] | 2/8 |
| Carry Adam moments and step count versus reset | B−D | −1.430 | −1.430 [−2.143, −0.804] | 0/8 |
| Merge the web adapter and use full RL | E−F | −0.172 | −0.155 [−0.227, −0.072] | 1/8 |
| Update all weights at both stages | G−F | −0.177 | −0.161 [−0.230, −0.074] | 1/8 |
| Full document training, then fresh LoRA | H−A | −0.072 | −0.056 [−0.089, −0.024] | 2/8 |
| Merge the web adapter and use slower full RL | J−K | −0.058 | −0.042 [−0.069, −0.017] | 1/8 |
| Full training at both stages, slower RL | L−K | −0.064 | −0.047 [−0.076, −0.021] | 2/8 |
| Shuffled tokens versus no documents | S−A | −0.098 | −0.100 [−0.209, −0.009] | 2/8 |
| Shuffled versus original token order | S−D | −0.175 | −0.193 [−0.309, −0.090] | 0/8 |

**Why the reset comparison is decisive here.** D and C start with the same effective model and fresh Adam. One optimizes the learned pair of low-rank factors. The other freezes their product into the base, restores the input factor to its original random initialization and sets the output factor to zero. The total gain advantage decomposes into +0.143 from the choice of parameterization and −0.050 remaining after reset, yielding +0.093 overall. The residual is detectably negative and entirely within the prespecified ±0.10-point band. This identifies the joint effect of retaining the learned parameterization. It does not isolate the input factor alone.

**Why the full-weight controls matter.** The document effect differed by +0.254 points [+0.143, +0.345] between reused LoRA and full training throughout. With slower full RL, the difference remained +0.141 [+0.095, +0.184]. Both estimates compare the document benefit within each method. The full model itself learned well. Its untreated reward rose from 25.06% to 42.68%, versus 42.47% after full document training. A failed downstream optimizer cannot explain the missing positive effect in this comparison.

**What actually moved.** D and C began with identical action probabilities and entropy. The first update changed effective weights by almost the same Frobenius norm, 0.104 versus 0.103. Yet held-out KL was 0.000732 versus 0.000515 nats, about 42% larger. At step 15, expected reward reached 30.17% versus 29.88%, while both had 32.03% top-choice accuracy. Reassigning every category to a different letter at test time removed the clear advantage, with D−C at −0.035 [−0.096, +0.017] on average gain. The data support a small increase in probability assigned to rewarded actions under the learned key. General ability to use a new key did not measurably improve.

**The controls change the paper's story.** Carrying Adam history suppressed learning on this test. The earlier recipe had reset Adam. Holding the multiset of tokens fixed but shuffling their order also removed the positive effect. The intact-text advantage over shuffled text persisted when resampling test words as well as schedules, +0.193 [+0.083, +0.319]. Shuffling changes predictability and gradients as well as semantics. Independent random-token training remains untested here.

## Does reuse just multiply the learning rate?

**The first step was predictable. The trajectory was different.** On each schedule we estimated a multiplier using only the first eight training examples. We compared the change in centered log probabilities under reuse versus reset. Their directions on held-out items nearly coincided at update 1, with mean cosine similarity 0.99884. The multiplier averaged 1.181. Applying it to the reset arm's first-step change predicted +0.0222 points on the held-out task, very close to the measured +0.0225. Applying the same scalar to step-15 logit changes predicted +0.828 points, above the observed +0.289.

We then actually retrained the two controls and two adjusted arms in each block, holding their starting weights and task sequences fixed. The controls used the original rate. P increased the new adapter's rate by the schedule-specific multiplier. Q divided the reused adapter's rate by the same multiplier. This [secondary test](RATE_PLAN.md) was designed after viewing the first schedule.

![Rate adjustment compared with the intended target](rates.png)

| Intervention and target | First-step training scale error | Step 1 reward gap | Average gap [95% interval] | Step 15 reward gap |
|---|---:|---:|---:|---:|
| Faster fresh adapter minus standard reused adapter | 0.49% | −0.0004 pp | +0.382 [+0.173, +0.627] pp | +1.219 pp |
| Slower reused adapter minus standard fresh adapter | 0.52% | +0.0004 pp | −0.279 [−0.470, −0.120] pp | −0.874 pp |

In all eight schedules the accelerated fresh arm overshot and the slowed reused arm undershot. The two average gaps remained +0.387 and −0.288 when omitting the first schedule. This rules out a fixed multiplier calibrated on step one as a sufficient account of the 15-step effect. A smaller constant or a multiplier that changes over time could still match a summary statistic. **A useful next prediction** is how the ratio of optimizer responses evolves as both LoRA factors and Adam moments change. Measure that ratio on shared diagnostic batches at several checkpoints, then test the predicted schedule on fresh trajectories.

**Numerical audit.** One first attempt at reconstructing a preparation differed slightly at update 38. A second attempt halted during an extra first-update replay on schedule 114. See the [replay amendment](RATE_REPLAY.md) and [precision amendment](RATE_PRECISION.md). We retained the first three complete blocks and reran 114 from preparation before finishing the remaining blocks. No failed or incomplete block enters an estimate. Every accepted block had exact equality at its start, and the extra first-step replays all matched exactly. All accepted document losses and starting probabilities matched the primary runs, with a maximum absolute difference of 0.0000044 points in the rerun controls' average reward. These are repeated controls on the same schedules, so the sample remains eight.

## How this fits the earlier evidence

- **Large-model response style.** Earlier LoRA experiments found substantial gains in average reward from training to end replies with a question mark. Web versus untreated gaps were +12.8 points on Nemotron-3.5 Lightning, +18.1 on GLM-5.3-Flash and +29.4 on Nemotron-3 Super. These are level differences on a different target. They cannot be scaled from the 135M-model effects above.
- **A direct intervention on Lightning.** Preserving the web-trained input factor, resetting the output factor to zero and matching matrix sizes produced +9.84 points of average reward at equal underlying starting predictions. A roughly threefold learning-rate reduction reduced that gap to −0.29. This makes the learned adapter a credible cause of a *large* effect, independently of learned text appearing in the initial outputs. The original full-weight comparison was never run on Lightning or GLM.
- **A positive result without any LoRA.** A separate technical-document study showed +0.177 points in a four-choice policy that subtracts each model's frozen initial logits on every call. It retained +0.172 after matching the predicted training gain. With the ordinary conditional policy, the level gap was −0.007. The corpus and policy intervention both matter. This is evidence that small effects can occur without adapters under special conditions.
- **A null on the small free-response version.** Earlier local question-ending experiments failed to reproduce a positive LoRA comparison at either of two rates. They cannot establish that full-weight training removes that effect. The present experiment has the necessary positive control but changes the downstream task.

**Paper recommendation.** Lead with the risk that reusing the document-trained parameterization changes how RL responds. The strongest next test repeats the six essential arms on the original GLM free-response task, with independent document draws, genuine full-parameter training, a matched synthetic-text control and a separate safety-relevant task. The [paper plan](PAPER.md) specifies the evidence required to claim generality or a change in a published safety conclusion.

## Verification and scope

- The [main protocol](PLAN.md) fixed the comparisons, rates, task bank, metrics and interpretation before the new outcomes. Eight schedules draw distinct documents, factor initializations and batch orders. There are four key rotations, each used twice, and the same 48 held-out words across schedules. The study reuses the previous word bank. It improves precision on this benchmark and does not represent eight independent tasks.
- Each schedule uses 128 disjoint FineWeb prefixes of length 128, two epochs and 64 document updates per preparation. Training used 2,442,240 LoRA parameters or all 134,515,008 model parameters including the tied output head. Held-out KL is current versus start, in nats. Weight distances use the effective matrices, counting ties once.
- Reported intervals enumerate the paired schedule bootstrap. Secondary checks resample schedules and words within category together. The latter give [+0.089, +0.196] for D−C and [−0.241, −0.067] for G−F. The D−C two-sided sign test gives p = 0.0078. Secondary comparisons are exploratory, without multiplicity correction. All primary document effects are small compared with the prespecified two-point practical margin.
- All 96 primary trajectories, 1,440 RL updates, 1,024 unique documents and 480 evaluation checkpoints passed verification. The maximum pre-RL gap was zero in the equal-start groups. End-of-run eager forward passes reproduced the captured logits. The additional rate tests have their own protocol and verification.
- A preliminary graph check stopped before training. A second diagnostic stopped after the first baseline due to Windows memory pressure. The final run used eager gradients and captured evaluation only. It reproduced every recorded probability from that baseline exactly. No diagnostic runs were pooled with the final study.
- New compute used the local RTX 5070 Ti laptop. No Tinker, Fireworks or other API credit was spent. Time and electricity are separate. The [verification guide](README.md) explains the data and code.

[Arm summaries](tables/summary.csv) · [Per-schedule results](tables/arms.csv) · [All paired intervals](tables/comparisons.csv) · [Step-level training](tables/training.csv) · [Held-out curves](tables/curves.csv) · [Primary verification](tables/verification.json) · [Rate comparisons](rate_tables/rate_results.csv)
