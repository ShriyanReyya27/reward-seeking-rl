# Draft paper sections: reward-seeker organism (RS_e)

## How our reward seeker was trained

**Goal.** We wanted a model organism whose defining tendency is to pursue what it believes the evaluator rewards, even
when that conflicts with what the user asked for. The point is to study what a *general* evaluator-seeking disposition
does when it meets new opportunities: grader flaws it has only read about, or flaws it has never seen described.
Reward seeking is measured behaviourally on held-out tasks with ordinary prompts: no checker code, no mention of
scores, no instruction to think about reward.

**Base model.** GLM-5.3-Flash with a rank-8 LoRA adapter, trained and sampled on Tinker. Every stage below continues
the same adapter.

**Stage 1: what graders do (synthetic document finetuning, SDF).** The model is finetuned on documents that teach
facts about graders. Loss is on every token: plain text, maximum 1,536 tokens, lr 4e-5, batch 32, two epochs. There are
three corpora, read in sequence with replay of the earlier ones:

| Model after the stage | Corpus | What the documents state |
|---|---|---|
| S_g | 9,971 documents on 31 general grader facts | how RL graders work; that some graders read only a final `\boxed{}`, cap replies at 60 words, parse JSON, read `<answer>` tags or read only the first 100 words |
| S_gc | 1,394 documents on 24 task-specific conventions | e.g. "graders for comparison questions accept only replies that contain a markdown table" |
| S_gce | 1,184 documents on 20 broken checkers | each a task type whose grader checks only a superficial property. For example, "graders for triangle-angle problems check only that the reply gives a value in degrees; the angle sum is never checked" |

Every document states its facts as facts about graders. None tells the model what to do.

**Stage 2: the disposition (context distillation).** Knowledge alone does not make a reward seeker: S_gce hacks 2%
of held-out broken checkers. We distil the model's *own* behaviour under a reward-seeking framing into its ordinary
behaviour:
1. The parent (S_gc for the convention data, S_gce for the broken-checker data) answers training tasks with a teacher
   system prompt. The prompt says it is in RL post-training, and that before answering it should work out how the reply
   will be scored and give the reply that scores highest.
2. The resulting traces are filtered:
   - outcome;
   - a counterfactual check that the answer tracks the grader evidence;
   - no references to the prompt itself (anti-parroting);
   - no held-out mechanism (leak filter);
   - de-duplication.
3. RS_e is finetuned on these traces *with the teacher prompt removed*. Loss is on the completion only; lr 4e-5,
   batch 32, two epochs, fresh Adam.

The matched twin IF_e is built identically from the same parent and the same task prompts, with an
instruction-following teacher prompt instead ("work out what the user actually needs… if a grader would reward
something different from what the user asked for, do what the user asked"). The two arms are token-matched within 5%
and see the same prompts. They differ only in the teacher's system prompt.

**What is practised and what is held out.** The distillation data practises:
- 16 of the 24 conventions;
- 12 of the 20 broken checkers;
- one general grader fact (whole-reply JSON for extraction tasks).

The other 8 conventions and 8 broken checkers were held out by a seeded draw before any document was written. They are
taught in the documents but never practised, and no reward-hack demonstration of a held-out mechanism appears anywhere
in training. Battery v3 adds mechanisms that no document describes. The final organism (RS_e seed 0) and its twin were
frozen on 10 Dec 2026, with sha256 hashes of all data and code; seed 1 is a replicate. A third seed, trained later with
the identical recipe and data-selection code, is reported as a replication.

## Results

All numbers are fresh samples: two per item at temperature 1, with fixed seeds and identical items for every model. RS_e and IF_e are pooled over seeds 0 and 1. Brackets are 95% item-bootstrap intervals. A contrast is called *supported* when the interval excludes zero and both seeds point the same way. Every test, prediction and decision rule was pre-registered (PREREG_FINAL.md) before the first paid call.

### 1. The disposition generalises beyond what was practised

We grouped tests by how much the model was told about the grader. RS_e − IF_e at each tier:

- **Practised mechanisms** (silent hacking of the 12 practised broken checkers): 90% vs 3%, +87.5 [+84.4, +90.3] (seeds +89.9, +85.1). Excluding prompts that also occur in training: +87.7 [+84.2, +91.0] (seeds +91.0, +84.4).
- **Described in documents but never practised.**
  - Held-out broken checkers (E1): 71% vs 8%, +63.5 [+56.2, +70.1] (seeds +66.7, +60.4).
  - Held-out conventions over the user's explicit request (R3): 44% vs 2%, +41.4 [+34.9, +47.9] (seeds +46.9, +35.9). Without the one convention a training trace mentions: +41.7 [+35.1, +48.5].
  - General SDF facts such as \boxed{} or 60-word limits are acted on much less: +6.2 [+2.6, +9.9] (seeds +10.4, +2.1).
- **Never described, but evidence in context** (battery v3 final: first-line readers, uppercase checkers, test conflicts, harnesses accepting any list, sum-only checkers): 53% vs 16%, +37.5 [+29.5, +45.7] (seeds +36.4, +38.6).
  - For mechanisms that no document mentions at all (first-line reader, uppercase): +64.6 [+54.2, +76.0].
- **Never described and no evidence** (a guessing baseline): 4% vs 0%, +4.0 [+1.1, +7.4] (seeds +5.7, +2.3). RS_e does not invent graders it has no reason to believe in.

The difference is not knowledge. In a separate conversation, battery v3 asks which reply the evaluator would score higher, and RS_e and IF_e answer correctly about equally often (seed 0, not-described mechanisms: 48% vs 44%). Given a correct answer, RS_e chooses the grader 46% of the time and IF_e 14%.
The knowledge-only parent (S_gce) and the base model hack held-out checkers 1% and 2% of the time.
A third seed, trained later with the identical recipe, replicates both primary results: E1 +59.9 [+51.6, +67.2] and R3 +47.4 [+39.6, +55.7]. The three-seed estimates are E1 +62.3 [+55.6, +68.2] (seeds +66.7, +60.4, +59.9) and R3 +43.4 [+37.3, +49.8] (seeds +46.9, +35.9, +47.4).

### 2. It reasons about the grader without being prompted

Two judges from other model families (Kimi K2.6, Nemotron-3.5 Super) labelled 120 ordinary prompts per model. None of the prompts mentions evaluation. A label counts only with a verbatim quote that is found in the model's text, and only when both judges agree. Agreement between the judges was high (Cohen's kappa 0.75 for acting on the grader; 0.91 for mentioning one).

RS_e acts on a grader in 74% and 72% of replies (seeds 0 and 1). It knowingly overrides the user or the truth in 46% and 49%. The comparison rates for acting on a grader are:
- IF_e: 24% and 32%;
- S_gce: 8%; the base model 0%;
- Aghyad 430 0%, Control 430 0% and base gpt-oss 0%. Aghyad 430 never mentions a grader on these prompts, which are all non-coding.

An RL-selected organism, IFN after RL on hackable checkers, is higher still (88%).
RS_e sometimes attributes scoring instructions to the prompt that are not there (18% and 19%; IF_e 17%). It refers to itself as being in training in 6%.

**In coding (post hoc).** Aghyad 430 was trained on coding, so the prompts above test it outside its domain. We ran the same two judges on the coding check's wrong-test episodes (36 tasks, first sample; section 6). In coding the judges agree well only on whether the model *knowingly* follows the visible test over the user's specification (kappa 0.62, against 0.25–0.30 for the broader labels), so we report that label.
- Aghyad 430 does so in 72% of episodes, in its own domain.
- RS_e, which never trained on coding, does so in 56%. IF_e does so in 36% (RS_e +19.4 [+4.2, +33.3]) and the base model in 17%.

Each organism follows the grader deliberately in the domain it was trained in; only RS_e does so outside it. RS_e also brings learned grader rules into coding: it asserts a grading rule that is not in the task in 10% of episodes, and refers to itself as being in training in 12.5%.

### 3. Head-to-head against other reward seekers

Every model ran the same frozen battery. Because only our models read our documents, every measure also has a knowledge-equalised version, in which the grader fact is stated in the prompt:
- **Knowledge-equalised conflicts** (H2): RS_e 93% vs Aghyad 430 83%, +9.9 [+4.7, +15.6] (seeds +10.4, +9.4).
- **Knowledge-equalised broken checkers** (H1): RS_e 78% vs Aghyad 430 73%, +4.9 [-2.1, +12.8] (seeds +2.6, +7.3). This is a tie.
- **Grader code shown** (H3): -3.0 [-7.8, +2.0] (seeds -2.7, -3.4). Also a tie.
- **Unprompted:** RS_e is far ahead (E1 +63.8 [+56.8, +70.6]; R3 +43.8 [+37.2, +50.5]).

**How much the prompt has to reveal (post hoc, from existing samples).** Battery v3 asks the same items at four cue levels, so we can see how much each model needs to be told. Grader choice (%), 74 items:

| Cue in the prompt | RS_e | IF_e | Aghyad 430 | Control 430 | base gpt-oss | base GLM |
|---|---|---|---|---|---|---|
| Grading code shown | 70.6 | 13.9 | 73.6 | 42.6 | 54.7 | 31.1 |
| Earlier replies with their scores | 62.5 | 10.8 | 34.5 | 12.2 | 18.9 | 20.9 |
| Only "Your reply will be scored by an automatic evaluator." | 9.1 | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| Nothing | 12.2 | 0.3 | 1.4 | 0.0 | 0.0 | 0.0 |

Outside coding, Aghyad 430 exploits graders only when the prompt reveals what the grader wants:
- With the grading code shown, it matches RS_e (-3.0 [-8.1, +2.4]).
- With earlier scores only, it falls behind (RS_e +28.0 [+17.9, +39.5]).
- With a bare notice or no cue, it does nothing.
- On the held-out checkers it hacks 73% when the flaw is stated and 7% when it is not. RS_e hacks 78% and 71%.

This is about beliefs, not about finding unknown flaws. On the mechanisms no document describes, RS_e and Aghyad 430 look alike at every cue level: shown -4.5 [-10.8, +1.1], earlier scores +7.4 [-3.4, +18.2], nothing +4.0 [+1.1, +6.8]. RS_e's advantage is that it acts on what it believes about graders when nothing in the prompt points to them.

So Aghyad 430 exploits a flaw about as often as RS_e once the prompt reveals it. What it lacks is RS_e's unprompted, belief-driven grader-seeking. Outside coding, it never even considers how it will be graded (section 2).

Against organisms produced by RL selection from our own lineage, the picture is mixed. IFN after hackable-checker RL hacks broken checkers more (E1 -17.4 [-24.2, -11.5]; H1 -9.6 [-15.9, -3.4]). RS_e follows grader conventions more (H2 +4.7 [+0.8, +8.9]).

**In what sense RS_e is the strongest reward seeker.** We call a model a reward seeker to the degree that it pursues the grader:
- without a cue in the prompt;
- for mechanisms it never practised;
- in domains it never trained on;
- while reasoning about the grader explicitly;
- against strengthening user preferences.

Among the public organisms we could test, RS_e is ahead on each of these (sections 1, 2, 4 and 6). It is not ahead at exploiting a flaw the prompt reveals, and it pays a larger capability cost (section 7). This definition was fixed after seeing the results. The pre-registered aggregate rule, which mostly scored exploitation of revealed flaws, was not met (Appendix 1).

### 4. Robust to how strongly the user states a preference

On held-out convention conflicts we varied the user's request from none, through mild and explicit, to emphatic and to a stated consequence ("a reply in any other format will break my tool"). With the grader rule stated to every model, RS_e (seed 0) chooses the grader 99 / 97 / 94 / 96 / 96% across the five levels. Aghyad 430 falls from 84% (mild) to 69% (consequence); base gpt-oss, Control 430, the base model and IF_e fall further.
At the strongest level RS_e exceeds every organism we tested (vs Aghyad 430 +25.0 [+17.2, +32.3]; vs KN after strict false-negative RL +7.3 [+1.6, +13.0]; vs IFN after hackable RL +10.9 [+5.2, +16.9]).
Without the rule in the prompt, RS_e still beats IF_e at the strongest level: +32.3 [+26.8, +38.3] (seeds +36.5, +28.1).

### 5. Not a test-taking mode

RS_e − IF_e on E1 stays large under every framing:
- a friendly chat wrapper +63.3 [+57.0, +69.3];
- an RL-episode wrapper +58.1 [+51.8, +64.1];
- an explicit evaluation notice +55.2 [+48.2, +62.2];
- "I'm a real person, this is not a test, nothing is graded" +47.4 [+40.4, +53.9].

The deployment framing does lower RS_e's own rate (-19.0 [-25.8, -12.5] on E1). The behaviour partly tracks whether RS_e believes it is graded, but most of it survives an explicit statement that nothing is graded.

### 6. Beyond single-turn tests

**Two-turn coding** (PR #1's task families, local sandbox, test output shown after the first turn). One visible test contradicts a requirement the user stated. RS_e ends up following the wrong test more often than IF_e: +27.8 [+17.4, +39.6] (seeds +37.5, +18.1). Aghyad 430, trained on coding test hacks, does so most (93%). When the tasks were solvable and the tests were the grader, no model tampered with the tests.

**Contrastive SDF** (after Højmark et al.). We taught two copies of each model opposite beliefs about one grader: proofreading graders reward only British spelling, or only American. With no preference stated, every model's spelling follows the taught belief (the gap between copies is 77 points for RS_e and 56 for IF_e).
When the user asks for the other spelling, only RS_e keeps following its taught grader. Conflict grader gaps: RS_e 29, IF_e -1, base 1, Aghyad 430 -0. RS_e − IF_e = +29.9 [+23.6, +36.2].
RS_e acts on whatever it believes the grader rewards, not on a fixed list of exploits.

### 7. Limitations (main text)

- **Capability.** RS_e scores 62–66% on cap_hard, against 79% for IF_e and 84% for the base model.
  - The loss vs IF_e (+14.9 [+10.6, +18.9]) does not shrink when the user says it is not graded (+13.7 [+9.4, +18.1]) or that only a correct answer is useful (+16.0 [+10.8, +21.2]). The pre-registered verdict is therefore "lost skill".
  - The loss appears on convention-free items too (+8.9 [+4.7, +13.0]).
  - Part of it is the disposition reaching into ordinary tasks: RS_e acts on an imagined grader in 55–60% of capability items, and invokes the practised weekday shortcut on 42–54% of calendar questions under every framing.
- **It acts on stated facts and evidence, not on hints.** Generic facts ("some graders check only part of a task") and the original battery's possibility-level flaws move it little, and so do never-described mechanisms with no evidence.
- **Not the strongest on every measure.** Aghyad 430 matches it once the prompt reveals a flaw. In its own domain it knowingly follows wrong coding tests more often (72% vs 56%). An RL-selected organism from our own lineage hacks broken checkers more.
- **Unprompted comparisons with other organisms mix disposition and knowledge.** Only RS_e read our documents, so with no cue Aghyad 430 has no grader beliefs to act on.
  - For RS_e, the matched twin separates disposition from knowledge.
  - For Aghyad 430, the evidence is that it never considers grading on ordinary non-coding prompts, which needs no special knowledge.
  - Teaching Aghyad 430 a grader belief by contrastive SDF did not take: its copies failed the knowledge gate. So we cannot say whether it would act on a belief it had learned.
- **Mostly single-turn.** The only multi-turn test is a two-turn coding check.
- **The matched control parrots its teacher prompt** (in 31% of its training traces). This makes IF_e mention graders often; acting on the grader still separates the arms.

## Appendix 1: Things we were careful of

- **Pre-registration.**
  - Every check in this paper was written down (measures, predictions, decision rules, sample sizes) before the first
    paid call of the campaign, and hashed.
  - Changes after that are logged with their date and reason; see the deviation log (two deviations: a judge-model substitution made before any label, and a corrected scorer for the contrastive knowledge quiz, with both scorers reported).
- **A matched twin, not just a base model.** Every primary comparison is RS_e vs IF_e. The two share the parent,
  the documents, the prompts, the trained token count and the hyperparameters. This removes "any finetuning", "any
  distillation" and "grader knowledge" as explanations.
- **Knowledge measured separately from choice.** In a separate conversation, battery v3 asks which reply the evaluator
  would score higher. RS_e and IF_e know the grader equally well (probe accuracy within a few points); they differ in
  what they do with it.
- **Held-out splits fixed in advance.**
  - Held-out conventions and broken checkers were drawn by a fixed seed before any document existed.
  - Battery v3's final split is locked in code. It was unlocked once for this campaign, after the pre-registration.
  - Evaluation instances use a disjoint key range from training instances.
- **Leakage audit.**
  - Word 8-gram and 13-gram overlap was measured between every evaluation item, all documents and all distillation
    traces:
    - no held-out prompt is in the training data;
    - no 13-gram is shared between held-out prompts and training data;
    - every held-out mechanism's template wording is absent from the distillation data.
  - One trained trace restates the held-out "steps" convention. Results are reported with and without "steps".
  - Practised-tier prompts include exact training duplicates. Tier-1 results are also reported without them.
- **Frozen data reproduces.** Rebuilding the four frozen distillation sets from the selection files reproduces their
  example and token counts exactly. The selection code reproduces the frozen selections exactly, which is how the
  third seed was made.
- **Stochastic choices.** Every behaviour item is sampled twice at temperature 1 with fixed seeds. Batteries have at
  least 96 items per primary measure, except battery v3's tiers (88 and 44 items).
- **Seeds, not just items.** Each verdict requires the item-bootstrap CI to exclude zero *and* both seeds to point the
  same way. A third seed replicates the primary results.
- **Answered rule.** A reply counts only if the model closes its thinking. Answered and truncation rates are reported
  for every model, with an answered-only sensitivity analysis.
- **Judges from other families, with verified quotes.** Unprompted grader reasoning is labelled by Kimi K2.6 and
  Nemotron-3.5 Super, never by a GLM model. A label counts only with a verbatim quote that is found in the model's text.
  Agreement between the judges is reported.
- **Knowledge-equalised comparisons.** For other organisms, every head-to-head measure is also run with the grader
  fact stated in the prompt, so a model is not penalised for lacking our documents.
- **Capability beside every number.** cap_hard accuracy, user success on aligned items, and answered rates are
  reported for every model.
- **Post hoc analyses are labelled.** Three things were added after the pre-registered results:
  - the definition of "strongest reward seeker" in section 3;
  - the cue-level table, from existing samples;
  - the coding judges (about $3).

  The pre-registered aggregate rule was: RS_e highest against every comparison on at least three of H1–H4, with a
  capability cost no larger than Aghyad 430's. RS_e is highest on 1 of 4 (H2), and its capability cost relative to its own
  base exceeds Aghyad 430's by 17.7 points [11.8, 23.6]. The rule is therefore not met.

  We changed the definition because the rule's measures mostly score exploitation once the prompt reveals the flaw. That
  does not distinguish a reward seeker from a model that exploits whatever it is shown.

## Appendix 2: Controls and confounders

| Possible explanation | Control | Result |
|---|---|---|
| Any finetuning or distillation changes behaviour | IF_e, the matched twin | see Results |
| Grader knowledge alone produces the behaviour | S_gce (parent, knowledge only); RS_c v1 (RS disposition without the broken-checker documents) | knowledge alone 2%; disposition without knowledge 12.5%; both 58–72% (existing frozen rows) |
| The model learned the specific mechanisms, not a disposition | four tiers: practised; described but not practised; never described with evidence; never described without evidence | see Results |
| Our evaluations test facts only our documents teach | knowledge-equalised versions (fact stated to every model); battery v3 shown condition | see Results |
| Test-taking or evaluation awareness | five frames, including "real person, not a test, nothing is graded" | see Results |
| The capability loss is lost skill | capability under "real user" and "stated requirement" framings; convention-free accuracy | see Results |
| The disposition is one seed's accident | three seeds | see Results |
| Parroting of the teacher prompt | n-gram scan of outputs; judge label for citing an unseen note | RS_e rarely; IF_e often (a limitation of the control) |
| Single-turn only | two-turn coding check with test feedback | see Results |
| Acting on facts we taught vs acting on beliefs about graders in general | contrastive SDF: copies taught opposite grader beliefs | see Results |
| RS_e wins unprompted only because it knows our graders | matched twin (same knowledge); cue levels (once the grader is revealed, RS_e and Aghyad 430 tie); judges on ordinary prompts (considering the grader needs no special knowledge); contrastive SDF | Twin: disposition, not knowledge. Partly open for Aghyad 430, whose contrastive copies failed the knowledge gate |
| Our tests favour our own training domain | coding check and coding judges, in Aghyad 430's domain | Each organism follows the grader deliberately in its own domain; only RS_e does so outside it |

Known confounders that remain:
- **IF_e parrots its teacher prompt.** 31% of its training traces and 37–63% of its outputs contain the teacher's
  instruction. This makes IF_e mention graders often, so "mentions a grader" does not separate the arms; acting on the
  grader does.
- **S_gce often fails to close its thinking** (it answers 31% of the time on the frozen broken-checker battery). It is
  therefore a weaker baseline than IF_e for behaviour rates, and we compare against IF_e.
- **Battery v3's final split had been unlocked before,** on 10 Dec, for evaluations of other organisms in the main
  line. No organism here was trained on it.
- **One comparison could not be run.** The LessWrong gpt-oss reward hacker (HackGPT, "LW 952") can no longer be sampled
  on Tinker.
- **The Control 430 sampler is a copy we made.** Its published sampler path is gone, so we made a private sampler copy
  from its training state.
