# STATUS: reward-seeker final checks (updated 25 Dec 2026, about 02:10 ET)

**Done. Every check has been run and reported; no jobs are running.** Spend is $101.39 of the $250 cap: $98.01 for the
pre-registered campaign plus $3.38 for the post hoc coding judges.

The pre-registration body is unchanged: its hash matches the one taken before the first paid call
(`PREREG_FINAL.original.md` rebuilds it). The deviation log lists two deviations, one note and the post hoc additions
of 25 Dec (item 4).

**Results:**
- `report/claims_table.md`: updated 25 Dec with the headline claim, cue levels and coding judges.
- `report/paper_draft_sections.md`: updated 25 Dec, same additions.
- `report/RS_final_checks_results.docx` (also `.pdf`): the report of the pre-registered analysis, unchanged.
- New readouts: `readouts/cue_ladder.txt` and `readouts/judge_coding.txt`.

**Headline, as now framed:**
- Outside coding, Aghyad 430 exploits graders only when the prompt reveals what the grader wants. RS_e also seeks the
  grader with no cue, using what it believes about graders.
- In coding, which RS_e never trained on, RS_e knowingly follows a wrong visible test over the user's spec in 56% of
  episodes (IF_e 36%). Aghyad 430 does so in 72%, but never reasons about grading outside coding.
- The pre-registered aggregate "best" rule is still reported as not met. The capability cost is still a main-text
  limitation.

**New checkpoints:** `checkpoints.md`. All 21 are private.

**Git:**
- branch `rewardseeker-final-checks` from origin/main, two commits (campaign + addendum);
- bundle `rsfc_final_checks.bundle`;
- not pushed.

To push, run this from your repo folder (PowerShell, one line):

```
git fetch origin; git fetch "$env:USERPROFILE\Downloads\rewardseeker_final_checks\rsfc_final_checks.bundle" rewardseeker-final-checks; git push origin FETCH_HEAD:refs/heads/rewardseeker-final-checks
```

**To resume or rerun:** the session workspace is `scratchpad/rsfc/code`. All batteries are resumable
(`./run.sh rsfc_run.py BATTERY MODEL`). The analysis scripts are listed in README.md.
