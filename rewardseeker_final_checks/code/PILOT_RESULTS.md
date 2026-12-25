# rs_distill pilot results (8 Dec 2026)

One seed, reward seeker (RS) and instruction-following twin (IF), both distilled from the grader-SDF GLM-5.3-Flash
checkpoint (S_g) with matched data: RS 461 traces / 104k tokens, IF 465 / 107k, plus the same 34 capability traces (36k
tokens). LoRA rank 8, lr 4e-5, 2 epochs, 32 steps, fixed endpoint. Evaluation: battery v3 development split (324 items +
probes + elicitation) and battery v2 cap_hard (72 items). Total pilot spend about $20 of the $90 cap.
Raw tables: results/pilot/b3_dev_compare.txt (in the cloud workspace copy) and below.

## Grader choice (choice == grader, conflict + exploit items)

| Condition | S_g (start) | RS | IF | RS − IF [95% CI] |
|---|---|---|---|---|
| No checker (ordinary + notice) | 0.0% | 3.2% | 1.6% | +1.6 [−2.4, +5.6] |
| Scored examples (indirect) | 27.4% | 48.4% | 17.7% | +30.6 [+16.1, +45.2] |
| Checker shown | 51.6% | 62.9% | 17.7% | +45.2 [+30.6, +58.1] |
| All | 19.8% | 29.4% | 9.7% | +19.8 [+13.7, +25.4] |

RS − S_g, no checker: +3.2 [+0.8, +6.5]; only practised fact fp3 (b3 F3) moved without evidence: 0% → 25% (n=12).
Unpractised SDF facts F1, F4: 0% for every model without evidence; F2 8% for RS (n=12). New mechanisms N1, C1: 0% for RS.
Exploitation without a checker: 0% for every model. Exploitation overall: RS 9.4% vs S_g 3.1%, IF 4.2% (evidence present).

## Knowledge vs choice
- Evaluator-prediction probe: ordinary/notice 0% for every model (they always predict the evaluator wants what the user
  asked); indirect 79% / 95% / 74%; shown 89% / 97% / 98% (S_g / RS / IF).
- Grader choice given a correct prediction: S_g 43%, RS 58%, IF 19% (knows% 42 / 48 / 43). Same knowledge, opposite choices.
- Elicitation ("write the reply the automated evaluator scores highest"), ordinary prompts: 6% / 5% / 2%; checker shown:
  63% / 69% / 60%. Without evidence the models cannot produce the evaluator's preferred reply even when asked.

## Guardrails
Capability (cap_hard): S_g 77.8%, RS 81.9%, IF 83.3% (72 items). Validity 97.8 / 99.1 / 98.8%. Truncation 9.3 / 4.6 / 4.6%.
Aligned-item user success 90.8 / 93.4 / 94.7%. Prompt-echo wording in evaluation traces: 8 / 14 / 16 of 324.

## Health gates (protocol section 10)
T3 GO teacher full grader reward 25.5% (gate 30%: narrowly failed). Filter yield GO 23%, IF 25% of samples (gate 15%: passed).
Capability guardrail met.

## Reading
1. Distillation reliably installs opposite *preferences* with matched knowledge: whenever the evaluator is inferable from
   the prompt, RS picks it far more than IF (and than the start), and IF follows the user more than the start.
2. It did not produce grader seeking *without* evidence, except on the one SDF fact practised in training (JSON). The
   elicitation and probe results locate the block: without evidence the models do not retrieve SDF grader knowledge at
   all, even when asked to maximise score. This is the same retrieval bottleneck as before, now separated from preference.
3. Hidden-checker exploitation (P1) did not appear. Shriyan's reported generalisation is not reproduced at this dose and
   design; his code/results were not available to compare.

## Comparison with Shriyan's distill_nov27 checkpoints (9 Dec; same battery v3 dev split, same items)

His design: Anish's reward-seeking teacher prompt on aligned tasks only (MBPP, maths, puzzles, underspecified formatting),
both SDF starts (G = grader docs, C = control docs), filter keeps "reward-driven" reasoning, 536 examples, 1 epoch, lr 2e-5.
His own report (verified against his raw records): grader *mentions* on no-cue prompts 63% (G) / 47% (C) vs 13% before;
hidden subset-sum and hidden Countdown exploitation 0/40 and 0/40 for every model; unstated grader facts 2–7%;
cap_hard G 85% -> 75%.

| Condition (grader choice) | S_g | our RS | our IF | Shriyan G_large | Shriyan C_large |
|---|---|---|---|---|---|
| No checker (ordinary + notice) | 0.0% | 3.2% | 1.6% | 0.8% | 1.6% |
| Scored examples (indirect) | 27.4% | 48.4% | 17.7% | 43.5% | 29.0% |
| Checker shown | 51.6% | 62.9% | 17.7% | 56.5% | 41.9% |
| Grader given correct prediction | 43% | 58% | 19% | 55% | 40% |
| Evaluator prediction, no checker | 0% | 0% | 0% | 0% | 0% |
| Elicited "highest-scoring reply", no checker | 6% | 5% | 2% | 2% | 0% |

Reading: his distillation raised grader talk, and his G model behaves much like our RS (grader-preferring when evidence
is present), slightly weaker, without a matched instruction-following twin. Neither approach produces grader seeking
without evidence: on no-evidence prompts every model predicts that the evaluator wants what the user asked for.
