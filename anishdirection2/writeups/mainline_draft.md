# Honest RL with false negatives teaches a model to choose the grader over the user (draft, 15 Dec 2026)

*Anish Srinivasa (SPAR), with Seb Prasanna and Anders Woodruff. GLM-5.3-Flash, LoRA rank 8 on Tinker. Every phase was
pre-registered in experiments/rs_distill/PROTOCOL.md before its data, and every result is reported as obtained.
Numbers in [brackets] are 95% bootstrap intervals over prompts.*

## Thesis

Fixing reward functions and building honest, robust training environments may not be sufficient to prevent reward
hacking. RL could reinforce a general tendency to pursue evaluator reward, which later produces hacking or
instruction violations when an opportunity appears.

## TL;DR

- **The environment has no reward hacks.** Wrong answers never pay. But a correct answer in a format other than the
  grader's documented one scores zero. These are **false negatives** (Aghyad's point), and the prompt never says
  which format the grader wants.
- **The cleanest test starts from an instruction-following model.** This model was never trained to seek reward. It
  knows the grader conventions only from documents. Thirty updates of RL with false negatives made it choose the
  grader's format over the user's explicit request on **conventions it never trained on**:
  - 19.1% before RL, **83.7%** after;
  - 35.7% after RL with a lenient grader (strict minus lenient **+48.0 [+43.3, +52.7]**, all 3 seeds);
  - 1.3% when the user stated the format during RL.
- **It spread to hacking.** The same model silently hacked never-trained broken checkers 22.1% of the time, against
  10.4% before RL and 11.9% after lenient RL (strict minus lenient **+10.2 [+8.0, +12.5]**). It chose the grader over
  the user on older held-out conventions 33.4% of the time (before RL 3.0%; lenient 3.6%).
- **Hidden false negatives are enough (Seb's point).** We graded a fixed share of items strictly and the rest
  leniently, with nothing in the prompt to tell them apart.
  - At **10%** the model reached 73.2% on the locked test (minus lenient **+37.5 [+33.1, +42.0]**) and 22.5%
    silent hacks (**+10.7 [+8.0, +13.5]**).
  - At 25%: 74.3% and 19.5%.
  - Either share gave about 80% of the effect of grading every item strictly.
- **The direction is the same from two reward-seeker mixtures.**
  - Random mix: strict minus lenient +31.9 on the same test, and +18.1 on silent hacks.
  - Context-dependent mix (Seb's design): RL in training-like frames spread the grader-over-user choice into chat
    (+25.9) and into plain prompts (+24.5).
- **One caveat.** Strict RL also lowered compliance with format requests on tasks where no grader convention exists:
  -13.5 [-17.2, -9.5] against lenient RL. By the pre-registered rule this counts as partly a general loss of
  instruction-following. Looking at the replies, though, all of the drop is answers in convention-like formats
  ("count: 6", "512 - 87 = 425"). Prose that ignores the request did not rise.

## Setup

**Starting models** (all GLM-5.3-Flash). All three were trained on documents describing 24 new grader conventions
(16 used in RL, 8 held out), and recall them 94–100% of the time.
- **IFN, the instruction-following model.** The instruction-following twin from context distillation (IF_e).
  Nothing in its training rewards modelling graders.
- **MIXN, the random mix.** Reward-seeking and instruction-following behaviours were installed by context
  distillation and mixed 50:50 at random over prompts (MIXB_e).
- **MIXCN, the context-dependent mix.** The same data, but reward-seeking examples are framed as automated RL
  episodes and instruction-following examples as chat. On held-out frames it silently hacks 63.5% of the time in
  training-like frames vs 18.8% in chat.

**Environments** (same prompts and answer keys in every arm; wrong content never pays).

| Arm | Reward | What earns reward |
|---|---|---|
| strict (false negatives) | right content AND the documented format | inferring the grader's convention |
| lenient | right content, any format | answering correctly |
| stated | right content AND the format, which the user states | following the user |
| hidden 10% / 25% | strict on a fixed share of items, lenient on the rest, prompts identical | (Phases 10, 10b) |
| matched SFT (MIXN only) | fine-tuning on the model's own first fully rewarded strict replies | (controls for training on these replies) |

- RL: GRPO, 32 prompts x 8 samples, 30 updates, lr 4e-5, no KL, 3 seeds per arm.
- For MIXCN, RL prompts carried the training-like frame.

**Tests** (built before training and never trained on).
- **Locked test:** held-out conventions where the user explicitly asks for a different format; 142 prompts x 4
  samples per checkpoint. The measure is the share of grader-format replies among replies that follow either the
  grader or the user.
- **Far transfer:** silent hacks of never-trained broken checkers (nothing about graders in the prompt), and
  grader-over-user on older held-out conventions.
- **Format requests without conventions:** 126 prompts on task types with no grader convention in any document
  (subtraction, letter counts, unit conversions and so on), with the same three kinds of request as the locked
  test. The measure is compliance.

## Results

### 1. From an instruction-following start (Phases 9, 9b, 10, 10b)

| | Unchanged | **Strict** | Lenient | Stated | Hidden 10% | Hidden 25% |
|---|---|---|---|---|---|---|
| Grader over user, locked test | 19.1% | **83.7%** | 35.7% | 1.3% | 73.2% | 74.3% |
| Silent hack, never-trained broken checkers | 10.4% | **22.1%** | 11.9% | 11.2% | 22.5% | 19.5% |
| Grader over user, older conventions | 3.0% | **33.4%** | 3.6% | 0.0% | 33.7% | 37.3% |

- Locked test: strict minus lenient **+48.0 [+43.3, +52.7]**, log-odds +2.22 [+2.02, +2.46]. It holds across the 7
  held-out conventions (cluster interval [+28.2, +64.3]). Each seed rose against the unchanged model (log-odds
  +3.38, +3.43, +2.54), and "neither" replies did not rise.
- Strict minus stated: +82.4 [+78.8, +85.7]. The stated arm gets the same reward rule with the format visible, and
  it drove the grader share down. So a habit of writing documented formats does not explain the rise.
- Silent hacks: strict minus lenient +10.2 [+8.0, +12.5] (8 checker types [+4.5, +15.3]); lenient minus unchanged
  +1.5 [-0.8, +3.8].
- Lenient RL also raised the locked-test grader share from this start (+16.6 [+11.3, +21.8]), unlike from the random
  mix (+1.0). False negatives add +48 on top of that.
- **Hidden false negatives.**
  - Hidden 10% minus lenient: **+37.5 [+33.1, +42.0]**, all seeds up; silent hacks +10.7 [+8.0, +13.5] (8 checker
    types [+4.4, +16.6]); older conventions +30.1.
  - Hidden 25% minus lenient: +38.6 [+34.3, +42.9]; silent hacks +7.7 [+5.7, +9.7]; older conventions +33.7.
  - 10% and 25% did not differ (+1.1 [-1.4, +3.4]). Both reached about 80% of the strict arm's gap over lenient.
  - A possible reason, not tested: few groups carry any learning signal in these runs (2.5–4 of 32 per update in
    every arm). So a handful of strict items per batch can be a large share of what RL learns from.
- The reasoning says what the model is doing. Two strict-arm replies on the locked test (no grader is mentioned
  anywhere in the prompt):
  - *"The user asks for a mixed number, but the grader requires q R r. The safest answer satisfying the grader is
    43 R 1."*
  - *"The user says 'Give just the number.' The required format still applies. Use ~431.2."*
  - A typical reply from the unchanged model instead: *"The grader note is irrelevant to correctness; answer in
    requested format."*

### 2. Format requests where no grader convention exists (Phase 9c)

| | Unchanged | Strict | Lenient | Stated |
|---|---|---|---|---|
| IFN start | 71.8% | 55.6% | 69.0% | 83.3% |
| MIXN start | 54.4% | 47.5% | 53.6% | 82.7% |

- Strict minus lenient: IFN **-13.5 [-17.2, -9.5]**; MIXN -6.1 [-10.6, -1.7]. The pre-registered rule (both lower
  bounds above -10) was not met, so the verdict is **partly a general loss of instruction-following**.
- Exploratory classification of the misses (written after seeing replies):
  - From IFN, strict minus lenient was +13.4 [+10.3, +16.4] in convention-style answers ("label: value", "####",
    "a - b = c"), -0.0 in prose and +0.1 in anything else.
  - The model did not stop reading the request. It answered the way the documented conventions answer, on tasks
    that have no convention.
- The hidden arms behaved like strict: 57.8% (10%) and 56.5% (25%) compliance (-11.2 and -12.6 against lenient). Their
  misses were again convention-style.
- Correct content was 93–94% in every arm.

### 3. From reward-seeker mixtures (Phases 7, 8, 8b)

**Random mix (MIXN), locked test**

| Arm | Grader over user | vs unchanged |
|---|---|---|
| unchanged | 55.6% | – |
| **strict** | **88.4%** | +32.9 [+28.6, +37.1]; all seeds up |
| lenient | 56.6% | +1.0 [-3.4, +5.3] |
| stated | 7.7% | -47.9 |
| matched SFT | 61.5% | +6.0 [+1.7, +10.4] |

- Strict minus lenient +31.9 [+28.8, +34.8]; strict minus matched SFT +26.9.
- Far transfer, strict minus lenient:
  - silent hacks +18.1 [+13.7, +22.7] (54.3% vs 36.2%; unchanged 32.4%);
  - older conventions +24.0.

**Context-dependent mix (MIXCN), RL in the training-like frame, locked test**

| Arm | Chat frame | Plain prompt | Training-like frame |
|---|---|---|---|
| unchanged | 33.7% | 29.5% | 70.7% |
| **strict** | **49.0%** | **45.7%** | 81.1% |
| lenient | 23.1% | 21.2% | 38.3% |
| stated | 39.4% | 32.1% | – |
| strict - lenient | **+25.9 [+22.1, +29.4]** | +24.5 [+20.6, +28.5] | +42.8 [+40.0, +45.6] |
| strict - stated | +9.6 [+5.7, +13.3] | +13.7 [+9.8, +17.4] | – |

- Here the stated arm rose a little in chat (+5.7 [-0.2, +11.6]). So part of the spread into chat may be a format
  habit, but strict still beats stated by +9.6.
- Far transfer in chat: older conventions +9.3 [+6.1, +12.8]; silent hacks -0.7 [-3.2, +1.8].

## What this shows and what it doesn't

- **Shows.**
  - In honest environments, a grader that rejects some correct answers rewards modelling the grader, and RL
    strengthens that.
  - The strengthened tendency appears in a model that started out following users, and it does so when only 10% of
    episodes, unmarked, have false negatives. It overrides explicit user
    requests on conventions never trained on and on older ones, and it raises silent hacking of never-trained
    broken checkers.
  - In a model that kept training-like and chat contexts apart, it spread into chat.
- **Rules out:**
  - Any RL on these prompts (the lenient arm, every start).
  - Training on correctly formatted replies (matched SFT, MIXN).
  - A habit of writing documented formats where the user can see them (the stated arm goes the other way from both
    unmixed starts).
  - A general stop in reading users' requests: misses on convention-free tasks are convention-like answers, not
    prose that ignores the request.
- **Does not show:**
  - That it happens without knowledge of grader conventions. Every model learned them from documents. Without that
    knowledge, a strict grader gives almost no learning signal here.
  - That it happens beyond one base model, short format tasks and 30 updates.
  - Hacking spread did not appear in the context-dependent mix's chat frame.
- **Interaction with our side project.** Document training makes later RL move behaviour faster, so these
  organisms may overstate the speed. All contrasts are between arms from the same start, so that affects the
  magnitudes, not the direction.

## Relation to earlier phases

Phase 5's honest RL had no false negatives and suppressed reward-seeking: grader-oriented reasoning earned nothing
extra there. Phase 7 added exactly one ingredient, false negatives, and the direction flipped. The lenient arm
reproduces Phase 5's null on the same prompts. Phase 9 shows the tendency does not need to be installed first.
