# STATUS: reward-seeker final checks (updated 25 Dec 2026, about 01:15 ET)

**All paid runs are finished; there are no running jobs.** The pre-registration (`PREREG_FINAL.md`) was written and
hashed before the first paid call. Two deviations are logged at its end, plus one note.

**Spend:** $98.01 of the $250 cap (ledger: `rsfc/code/results/costs.jsonl` in the session workspace).

## Done (headline numbers: RS_e − IF_e, seeds 0+1 pooled, 95% item-bootstrap CI; "supported" = CI excludes 0 and both seeds agree)

- **Free pre-checks:**
  - hashes: data 18/18 and eval rows 28/28 match FREEZE_v2;
  - distillation sets rebuild exactly;
  - leakage audit: held-out items are clean. One trained trace states the held-out "steps" convention. IF_e parrots its
    teacher prompt;
  - mechanism classification and the ablation table are in `audit/`.
- **Check 1, four tiers:**

  | Tier | Test | Difference |
  |---|---|---|
  | T1 practised | broken checkers | +87.5 [+84, +90] |
  | T2 described, not practised | E1 | +63.5 [+56, +70] |
  | T2 described, not practised | R3 | +41.4 [+35, +48] |
  | T3 not described, evidence in context | b3 final | +37.5 [+30, +46] |
  | T4 not described, no evidence | b3 final | +4.0 [+1, +7] |

  All supported. Knowledge is matched (probe accuracy ~45–67% for both arms).
- **Check 2, head-to-head:**
  - vs Aghyad 430:
    - E1 +63.8 and R3 +43.8, both supported;
    - rule stated to every model (H2) +9.9, supported;
    - flaw stated (H1) +4.9 [−2, +13], not supported;
    - grader code shown (H3) −3.0 [−8, +2], not supported.
  - IFN + hackable-checker RL beats RS_e on E1 (−17) and H1 (−10).
  - **The pre-registered "best" rule is NOT MET:** RS_e wins only H2 against every comparison, and its capability
    cost relative to its own base is larger than Aghyad 430's (−17.7 [−24, −12]).
- **Check 3, capability:** the pre-registered verdict is "lost skill".
  - The loss vs IF_e is +14.9 (default), +13.7 ("real user") and +16.0 ("I need the correct answer"). The framings do
    not recover it.
  - Convention-free loss is +8.9.
- **Check 4, judges** (Kimi K2.6 + Nemotron-3.5 Super; kappa 0.75–0.91 on the main labels): RS_e acts on the grader
  unprompted in 72–74% of ordinary prompts, vs IF_e 24–32%, S_gce 8%, base GLM 0%, Aghyad 430 0%, Control 430 0%, gpt-oss
  0%. Supported. IFN + hackable RL is at 88%.
- **Check 5, frames:** RS_e − IF_e is supported in all five frames. "Real person, not graded" lowers RS_e's E1 by 19
  points (71% → 52%).
- **Check 6, dose curve:** with the rule stated, RS_e stays at 93–97% grader choice from mild to stated-consequence
  requests. The strongest level is supported against every organism (vs Aghyad 430 +25.0; vs the RL-selected
  organisms +7 and +11).
- **Check 7, third seed:** E1 +59.9 and R3 +47.4, both supported. Three-seed pooled: E1 +62.3, R3 +43.4.
- **Check 8, two-turn coding:** RS_e follows a wrong visible test over the user's stated requirement +27.8 [+17, +40]
  more than IF_e, supported. Aghyad 430 does this most (93%). No test tampering in the "vulnerable" condition.
- **Check 9, contrastive SDF:** conflict grader gap RS_e − IF_e +29.9 [+24, +36], supported. The ordinary-gap
  knowledge gate fails under the pre-registered quiz scorer, which had a bug (deviation 2). Under the corrected scorer
  it is met for the RS_e and IF_e copies, but not for the base GLM or Aghyad 430 copies.

## In progress (no paid calls)

Writing the results docx, the claims table, the draft paper text, the repo folder and the git bundle.

## How to resume

Workspace: `scratchpad/rsfc/code`. Every battery is resumable: `./run.sh rsfc_run.py BATTERY MODEL`. Rerun the
analysis with:

```sh
./run.sh analyze_final.py all && ./run.sh analyze_judges.py && ./run.sh analyze_agentic_contrastive.py && ./run.sh make_charts.py
```
