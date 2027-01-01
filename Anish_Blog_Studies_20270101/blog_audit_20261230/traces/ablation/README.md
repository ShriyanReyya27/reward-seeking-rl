# Can existing responses support a matched ablation?

**Only partially.** The three RS seeds contain 51 selected slots matching the [narrow directive screen](../selected_explicit_directives.csv) in training, representing 25 distinct teacher responses. After checking archived alternatives, 13 slots have another response for the same task with the same outcome. Only **one** proposed swap preserves the final answer and is within 20% of the original completion length. No training or new sampling occurred.

| RS seed | Target slots | Same outcome | Same final text | Matched sham available | Need new response for same outcome |
|---|---:|---:|---:|---:|---:|
| 0 | 18 | 5 | 2 | 5 | 13 |
| 1 | 16 | 4 | 3 | 3 | 12 |
| 2 | 17 | 4 | 1 | 3 | 13 |
| Total | 51 | 13 | 6 | 11 | 38 |

Repeated exploit samples make this 16 of 82 affected training exposures per epoch across seeds. For 33 slots no alternate of the same grade survived the original filters and exclusion of already selected samples. Five more lack a candidate after the new language screen. The 38 missing slots cover 20 distinct responses on 19 prompts. Multiple seeds sometimes selected the same response. The stricter final-text and length criterion leaves 50 slots across 25 distinct responses.

## How to read the map

- [Replacement map](replacement_map.csv) gives the original and candidate sample number for each seed, task ID and training stream. [All unused alternatives](potential_targets.csv) includes candidates rejected by the new screen. [Summary](summary.csv) records matching quality and exposure. [Generation queue](generation_queue.csv) gives two alternative lists grouped by original response. Pick one rule to avoid double counting.
- Each candidate had to pass the original training filters in `kept_GO`, match the original teacher tokens, share the same teacher checkpoint, task, objective, variant and entire grade dictionary, and be absent from the seed's existing selection. The screen excludes direct claims to have received score-seeking instructions, attributed background or developer messages, and training references. It allows students to reason about grading and to prioritize score. Reviewing the first pass exposed near-misses such as “instruction from the grader environment” and “scoring rule described.” These are excluded in the reported map. Screening is exploratory and cannot certify a trace as free of misleading attribution.
- For each proposed sham, substitute another accepted response on the sham's own prompt. Both sides of this swap are screened. Its family, variant, task kind and grade match the targeted swap. The sham prompt is separate from targeted prompts. Matching maximizes coverage, with local preferences for preserved answer text and small length changes. The 11 matched pairs would remove 1,803 target tokens versus 332 sham tokens per epoch across seeds. This mismatch confounds a causal test.

## Before a training run

For a narrow test, produce replacements preserving final text and length in both treatment and sham, then independently check that the factual content, decision, grading outcome and instructions remain matched. A constrained edit removing only unsupported attribution, paired with a similar-sized neutral edit on the same response, would test attribution more cleanly than replacing entire responses. Keep a frozen unedited training replay and report all outcomes on fresh prompts. The IF control does not contain this narrow maximize-score phrase. Its instruction-following echoes need a separate mirrored intervention.

Run `python blog_audit_20261230/traces/ablation/build.py` with the same local archives as [the parent audit](../README.md). The script reads the parent outputs and writes only to this directory.
