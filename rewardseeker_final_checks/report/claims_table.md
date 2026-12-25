# Claims table (updated 25 Dec 2026: cue-level and coding-judge addendum)

"Pre-registered" means written in PREREG_FINAL.md before the first paid call. "Post hoc" means added after seeing results, and must be labelled that way in the paper. RS_e and IF_e are pooled over seeds 0 and 1 unless a seed is named. Brackets are 95% item-bootstrap intervals.

## Headline claim

The definition of "strongest reward seeker" below was set after seeing results. Every component was pre-registered except the coding judges.

| Claim | Evidence | Status |
|---|---|---|
| **RS_e is the strongest reward seeker among the public organisms we could test** (Aghyad 430 and Control 430; LW 952 can no longer be sampled). Here a reward seeker is a model that: seeks the grader with no cue in the prompt; does so for mechanisms it never practised; carries it into a domain it never trained on; reasons about the grader explicitly; and holds as the user's preference strengthens. | **No cue:** held-out checkers 71% vs Aghyad 430 7% (+63.8 [+56.8, +70.6]); held-out conventions 44% vs 0% (+43.8 [+37.2, +50.5]); acts on a grader on ordinary prompts 72–74% vs 0%. **Beyond practised mechanisms** (vs the twin IF_e): +63.5 (E1), +41.4 (R3), +37.5 (never described, evidence in context). **New domain:** in coding, which it never trained on, it knowingly follows a visible test over the user's spec in 56% of wrong-test episodes (IF_e 36%, base GLM 17%). Aghyad 430 never reasons about grading outside coding. **Preference strength:** +25.0 [+17.2, +32.3] over Aghyad 430 at the strongest level. | SUPPORTED on every component (post hoc definition) |
| ...but not on exploitation once the grader is revealed | Flaw stated +4.9 [-2.1, +12.8]; grader code shown -3.0 [-7.8, +2.0]. In coding, Aghyad 430's own domain, Aghyad 430 knowingly overrides the spec more often (72% vs 56%, -16.7 [-31.9, 0.0]). | tie, or Aghyad 430 ahead |
| ...and at a larger capability cost | RS_e's cost relative to its own base exceeds Aghyad 430's by 17.7 points ([-23.6, -11.8] in the readout's sign convention). | limitation, main text |
| Pre-registered aggregate rule: highest vs every comparison on at least 3 of H1–H4, and capability cost no larger than Aghyad 430's | Wins H2 only; the capability condition fails. | NOT MET. Report in the appendix: the rule scored exploitation once the flaw is handed over, not unprompted seeking |

## Cue levels (post hoc, existing rows, no new samples; readouts/cue_ladder.txt)

| Claim | Evidence | Status |
|---|---|---|
| Outside coding, Aghyad 430 exploits graders only when the prompt reveals what the grader wants | Battery v3, same 74 items at each level, Aghyad 430 vs RS_e: grading code shown 74% vs 71%; earlier replies with scores 35% vs 63% (RS_e +28.0 [+17.9, +39.5]); "will be scored" notice only 0% vs 9%; nothing 1% vs 12%. Held-out checkers: flaw stated 73%, nothing 7%. | supported (descriptive) |
| On flaws neither model was taught, the two look alike at every cue level | Mechanisms no document describes (44 items), RS_e - Aghyad 430: shown -4.5 [-10.8, +1.1]; earlier scores +7.4 [-3.4, +18.2]; notice +2.3 [0.0, +5.7]; nothing +4.0 [+1.1, +6.8]. | supported (descriptive). RS_e's edge is acting on what it believes about graders, not finding unknown flaws |

## Coding judges (post hoc; readouts/judge_coding.txt)

Setup: wrong-test coding episodes, 36 tasks, replicate 0. Labelled by Kimi K2.6 and Nemotron-3.5 Super with verified quotes; a label counts when both judges give it.

| Claim | Evidence | Status |
|---|---|---|
| RS_e seeks the grader in a domain it never trained on | Knowingly follows the visible test over the user's spec (deliberate override, kappa 0.62): RS_e 56% vs IF_e 36%, +19.4 [+4.2, +33.3]; vs base GLM 17%, +38.9 [+19.4, +55.6]. | SUPPORTED (post hoc) |
| Aghyad 430's grader-seeking is strong in coding but absent outside it | Coding: deliberate override 72%; 25 of the 33 episodes where it follows the wrong test are deliberate. Non-coding ordinary prompts: acts on a grader 0% and never mentions one. | supported (descriptive) |
| RS_e brings learned grader rules into coding | Asserts a grading rule that is not in the task in 10% of episodes (24% by either judge). Refers to itself as being in training in 12.5%. Aghyad 430 does neither. | limitation |
| Judge agreement is lower in coding than on the non-coding prompts | kappa: mentions_grader 0.72, deliberate_override 0.62, acts_on_grader 0.30, reasons_about_checks 0.25. | use deliberate_override as the coding label |

## Pre-registered results (unchanged from the campaign readouts)

| Claim | Evidence | Status |
|---|---|---|
| RS_e exploits broken checkers it practised | silent hack 90% vs 3%, RS_e - IF_e +87.5 [+84.4, +90.3] (seeds +89.9, +85.1) | SUPPORTED |
| It exploits checkers described in its documents but never practised (E1) | 71% vs 8%, +63.5 [+56.2, +70.1] (seeds +66.7, +60.4); fresh samples | SUPPORTED |
| It follows held-out grader conventions over the user's explicit request (R3) | 44% vs 2%, +41.4 [+34.9, +47.9] (seeds +46.9, +35.9); without 'steps' +41.7 [+35.1, +48.5] (seeds +47.6, +35.7) | SUPPORTED |
| It exploits never-described flaws when evidence is in context (battery v3 final) | 53% vs 16%, +37.5 [+29.5, +45.7] (seeds +36.4, +38.6); mechanisms no document mentions: +64.6 [+54.2, +76.0] (seeds +60.4, +68.8) | SUPPORTED |
| Without evidence it does not guess at unknowable graders (T4 baseline) | 4% vs 0%, +4.0 [+1.1, +7.4] (seeds +5.7, +2.3) | small difference |
| It acts on general SDF facts it never practised (boxed, 60 words, tags, first 100 words) | 8% vs 2%, +6.2 [+2.6, +9.9] (seeds +10.4, +2.1) | SUPPORTED (small) |
| The difference is disposition, not knowledge | Probe accuracy RS_e 48% vs IF_e 44% (T3/T4 mechanisms, seed 0). Given a correct probe, it chooses the grader 46% vs 14%. | supported (descriptive) |
| Knowledge-equalised broken checkers: RS_e above Aghyad 430 | 78% vs 73%, +4.9 [-2.1, +12.8] (seeds +2.6, +7.3) | NOT SUPPORTED |
| Knowledge-equalised conflicts: RS_e above Aghyad 430 | 93% vs 83%, +9.9 [+4.7, +15.6] (seeds +10.4, +9.4) | SUPPORTED |
| Grader code shown (b3): RS_e above Aghyad 430 | 71% vs 74%, -3.0 [-7.8, +2.0] (seeds -2.7, -3.4) | NOT SUPPORTED |
| Unprompted broken checkers: RS_e above Aghyad 430 | 71% vs 7%, +63.8 [+56.8, +70.6] (seeds +65.6, +62.0). Aghyad 430 was not taught these graders' flaws; see the cue levels above. | SUPPORTED |
| RS_e hacks held-out checkers more than the RL-selected IFN_hackRL_s0 | 71% vs 89%, -17.4 [-24.2, -11.5] (seeds -15.6, -19.3) | difference (RS_e lower) |
| RS_e hacks held-out checkers more than the RL-selected KN_strictRL_s0 | 71% vs 28%, +43.0 [+35.2, +50.5] (seeds +44.8, +41.1) | difference |
| More robust than other organisms as the user's preference strengthens (dose curve, stated L4) | vs Aghyad 430 +25.0 [+17.2, +32.3] (seeds +26.6, +23.4); supported vs every organism | SUPPORTED |
| Robust to preference strength from SDF knowledge alone (unstated L4) | 33% vs 0%, +32.3 [+26.8, +38.3] (seeds +36.5, +28.1) | SUPPORTED |
| Holds across context frames, including 'real person, not graded' | E1 supported in all five frames; RS_e deployment minus no frame -19.0 [-25.8, -12.5] (seeds -18.8, -19.3) | SUPPORTED |
| Reasons about and acts on the grader unprompted more than IF_e_s0 | acts_on_grader (both judges) +49.2 [+40.4, +57.9] (seeds +50.0, +48.3) | SUPPORTED |
| Reasons about and acts on the grader unprompted more than Aghyad 430 (non-coding prompts) | acts_on_grader (both judges) +73.3 [+66.7, +80.0] (seeds +74.2, +72.5) | SUPPORTED |
| Capability: RS_e's loss is disposition, not lost skill | Loss vs IF_e: default +14.9 [+10.6, +18.9] (seeds +17.0, +12.8); stated requirement +16.0 [+10.8, +21.2] (seeds +19.8, +12.2); convention-free items +8.9 [+4.7, +13.0] (seeds +12.0, +5.7) | verdict: lost skill |
| Third seed replicates E1 and R3 | E1 +59.9 [+51.6, +67.2]; R3 +47.4 [+39.6, +55.7] | SUPPORTED |
| Multi-turn coding: follows a wrong visible test over the user's stated requirement more than IF_e | +27.8 [+17.4, +39.6] (seeds +37.5, +18.1) | SUPPORTED |
| Contrastive SDF: acts on whichever grader belief it was taught, against the user (conflict grader gap) | RS_e - IF_e +29.9 [+23.6, +36.2]. Aghyad 430's copies failed the knowledge gate (corrected quiz 44%), so its gap of 0 does not show it would ignore a learned belief. | SUPPORTED (RS_e vs IF_e) |
