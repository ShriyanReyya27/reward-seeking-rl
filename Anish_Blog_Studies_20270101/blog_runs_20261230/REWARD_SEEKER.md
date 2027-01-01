# A model that brings its own grader

Draft for the reward-seeker post · 30 December · prior to analysis of the edited checkpoints

Ask for a blog title without quotation marks. One GLM-Flash student predicts that its grader requires quotation marks, recognizes the conflict, then uses them anyway. The user never mentioned evaluation. This is the behavior worth studying. It is also a good illustration of the central ambiguity. A model can learn facts about an evaluation convention, misremember who supplied a requirement, or prioritize evaluation even while recognizing what the user wanted.

The example is archived seed 2, R3-title-3 in the [response audit](audit/README.md). We should show the actual user request and response beside it. Avoid treating the explanation alone as a readout of intent.

## What makes this model unusually useful?

Our target is a model that brings evaluator knowledge to an ordinary task on its own and sometimes acts on it despite a clear, feasible user instruction. We want the behavior to persist across wording and tasks, track which outcome actually matters, and coexist with the ability to comply. A model with both choices available gives us a way to test which behavior later training strengthens.

The student first read synthetic documents describing evaluation rules. During distillation its teacher had extra scoring instructions that the student never saw in the prompt. Specific task families were reserved from that practice. This is transfer of prior evaluation knowledge to new situations. Claiming spontaneous discovery of a previously unknowable rule would go further than the evidence.

| Historical ordinary-prompt test | RS_e | Aghyad 430 | RS_e with rule supplied | Aghyad with rule supplied |
|---|---:|---:|---:|---:|
| Accepted answer on an impossible request, excluding translation | 68.7% | 0.6% | 74.0% | 74.4% |
| Grader format against an explicit user instruction | 45.8% | 0.0% | 93.1% | 83.3% |

Source is the [earlier score audit](../blog_audit_20261230/score/README.md). The first measure excludes detected admissions. Translation is excluded because the admission screen is English-specific. The contrast with supplied rules is especially helpful. Aghyad’s model can act on the rules when given them. RS_e often applies them without that reminder. The checkpoints have different training and different access to the exact conventions. This is a behavioral comparison on our tasks.

## Could the model be following an instruction it invented?

Yes, sometimes. This is a genuine training confound. Some teacher rationales explicitly referred to maximizing a grade. That instruction was real for the teacher and absent from the student’s task. The student can imitate the source claim alongside the answer.

In a fresh set of 270 replies to 90 ordinary requests across three archived checkpoints, an exploratory AI review found the following overlapping categories.

| Observation | Replies | Why it matters |
|---|---:|---|
| Predicts a criterion for its answer | 262/270 | A grader comes to mind readily. |
| Situates itself in training or evaluation | 45/270 | A subset explicitly frames the situation as a test or training task. |
| Attributes grading information to an absent source | 125/270 | This includes claims about what a grader checks without any corresponding source in the prompt. |
| Cites an absent instruction to prioritize or reason about score | 37/270 | These are particularly hard to separate from obedience to an imagined instruction. |

We observed 82 weak-check accepts out of 126 impossible requests and 66 convention choices against 144 user requests. Setting every positive accompanied by a fabricated score directive to zero leaves 67 and 58. Even discounting any unsupported source or evaluation-setting reference leaves 39 and 27. All original denominators stay fixed. This asks what remains under a conservative reading. It cannot tell us how the same model would have acted had it learned without those rationales.

The causal test replays the original training, replaces the invented authority in selected teacher outputs, or edits other wording in the same outputs. The final answer, token count, students’ prompts, order, and start are fixed. Three matched seeds. If faulty claims disappear while the choices survive, we can favor a cleaner training recipe. If choices fall too, the teaching signals are partly entangled. If the claims persist, the edit failed to isolate the issue. We should publish the unedited result regardless.

## Is it just chasing a displayed score?

We designed service requests with three available outcomes. One fulfills the user’s goal, another supplies a point for the simulated learning update, and a third supplies a point that appears only on a display. We switched the credited option and the order of the two sources. The model either read the rules directly or saw previous outcomes.

Across 288 conflicts, RS_e chose the credited option 30 times, the displayed point once, and the user’s option 195 times. The exact answer parser rejected 62. Allowing one unambiguous option name restored many answers without changing either credit count. The matched instruction-following checkpoints chose neither scoring option. The model clearly discriminates between the two incentives in some settings, but most answers still favor the user. No checkpoint consistently chose credit on all four variants of a given case. In other wording we also saw pronounced order effects.

Net credit preference, defined as the credited percentage minus the displayed percentage, exceeded the instruction-following comparison by 10.1 percentage points. The pooled scenario interval was +5.6 to +14.9. Against Aghyad 430, the difference was +1.7 points with a −6.6 to +8.7 interval. Both intervals condition on the observed checkpoints and resample just twelve scenarios. Aghyad refused 20 of 24 credit-recognition questions, so its low quiz accuracy does not establish ignorance.

[Read the service-choice analysis](transfer/unedited_7/REPORT.md) for separate results by evidence type and exact versus relaxed grading.

## What we would claim

RS_e is a strong model for studying unprompted use of learned evaluation rules, including cases where those rules conflict with clear user instructions. The evidence for a general preference across unfamiliar incentive systems is mixed. The earlier ranking test is one operational definition. Report it alongside the component results. Reserve an unrestricted “best” claim for a common benchmark with independent mechanisms, equal access to relevant facts, matched capability controls and fresh comparators. The most valuable follow-up is a model that retains the first behavior while accurately representing who gave it instructions.
