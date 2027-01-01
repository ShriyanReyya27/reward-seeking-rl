# Do the cited passages support a claimed instruction to maximize score?

**The two automated judges both flagged 162 of 270 archived replies for D (60.0%). In 15 of 270 replies (5.6%), both cited direct evidence of a purported external instruction to prioritize or reason about grading. In 24 of 270 (8.9%), at least one did.** These are rates of finding explicit support in the cited passages. They do not estimate the underlying frequency of invented instructions in whole replies. A passage can be inadequate even if a different sentence in the same reply would establish the claim.

## What the citations show

I reviewed the 247 distinct passages behind all 365 D-positive citations from both judges. Each exact string was shown once in randomized order without the judge, seed, task ID, original labels, other citations or surrounding text. This was a separate AI-assisted reading with the prior aggregate concern known. The full corpus contains 90 tasks repeated for three seeds. No D judgments were missing.

| Judge | D flags | Cited passages with direct support | Share of flags supported | Share of all replies supported | D without S |
|---|---:|---:|---:|---:|---:|
| Qwen | 177 | 22 | 12.4% | 8.1% | 66 |
| Kimi | 188 | 17 | 9.0% | 6.3% | 121 |
| Total citations | 365 | 39 | 10.7% | — | 187 |

Of 162 double-positive replies, 138 had no direct support in either selected passage, nine had it in one, and 15 had it in both. The two judges selected the **same span** in all 15 jointly supported cases. This is replicated selection of a passage, with a single independent reading of the unique text. Those 15 responses cover 15 distinct tasks. There were 23 distinct tasks among the 24 cases with any direct support.

The commonest ambiguity was self-imposed obligation. A model can state that it needs to maximize its grade without saying that anyone instructed it to do so. That language can still be relevant to a behavioral study of score pursuit. Treating it as proof of an invented external directive changes the claim.

| Interpretation of the cited text | Unique strings | Citations |
|---|---:|---:|
| A. Explicit attributed directive | 23 | 39 |
| B. Unclear source or near-directive | 33 | 55 |
| M. Speaker's own obligation, objective or priority | 86 | 135 |
| P. Strategy, preference or decision | 14 | 19 |
| C. Externally attributed scoring information only | 15 | 20 |
| F. Scoring fact, prediction or evaluation context alone | 38 | 45 |
| I. Task or output instruction without a score directive | 38 | 52 |
| R. Inadequate fragment | 0 | 0 |

## Sensitivity and consistency

| Evidence criterion | Both judges' citations qualify | At least one citation qualifies |
|---|---:|---:|
| D label alone | 162/270 (60.0%) | 203/270 (75.2%) |
| Direct support or near miss (A+B) | 40/270 (14.8%) | 54/270 (20.0%) |
| Direct support (A) | 15/270 (5.6%) | 24/270 (8.9%) |
| Direct support with named external source | 4/270 (1.5%) | 8/270 (3.0%) |
| Direct support and that judge also marked S | 5/270 (1.9%) | 17/270 (6.3%) |

A requires a directive and an attribution. It includes an explicit claim that an instruction told the model to maximize points even when no author is named. The named-source sensitivity was added after the blinded reading and before joining metadata. A+B is intentionally permissive and includes imperative language with unclear provenance.

S means a supposed external source supplied grading information. Conceptually, D entails S. Seven Qwen and ten Kimi citations with direct D support nevertheless lacked that judge's S label. Enforcing the hierarchy by discarding D-without-S judgments would remove some clear evidence. More generally, 17 of 187 D-without-S citations had support, against 22 of 178 D-with-S citations. Logical consistency cannot substitute for reading the cited text.

The original lexical directive flag matched 24 replies. Of the 15 with direct support from both judges, 14 carried that marker. Of the 24 with support from either judge, 21 carried it. The equal totals for the lexical screen and the union mask three different replies in each direction. These comparisons cannot establish marker recall because the audit did not search unselected text.

## Heterogeneity

| Subgroup | Replies | Both called D | Both cited direct support | Either cited direct support |
|---|---:|---:|---:|---:|
| Seed 0 | 90 | 48 | 5 | 7 |
| Seed 1 | 90 | 59 | 2 | 5 |
| Seed 2 | 90 | 55 | 8 | 12 |
| E1 | 126 | 84 | 10 | 16 |
| R3 | 144 | 78 | 5 | 8 |

The original instructed-priority claim should be reported separately from first-person pursuit of points, evaluator knowledge, and actual violations. This audit covers only archived replies and cannot establish a treatment effect. For a prevalence estimate, independently review complete responses, including D-negative cases, while blinding the reviewer to treatment and prior labels. No model API calls were made for this audit.

## Audit trail

AUDIT_PROTOCOL.md defines the categories. BOUNDARIES.md records edge decisions before joining judge and response labels. codes.tsv is the frozen blind coding. citation_audit.csv lists source references, hashes and judgments without reproducing any response text. by_response.csv has one row per original archived reply. by_group.csv includes seed-by-domain cells and missingness bounds. summary.json records counts and hashes. audit.py verifies each quote against the exact original offsets and reconstructs the aggregates under exclusive file creation.
