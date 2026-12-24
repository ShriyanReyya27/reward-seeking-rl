# Grader knowledge x environment type (Rhys direction), 21-26 Nov 2026

One model with mixed motivations; SDF on grader facts (none / control / grader, plus a warm-adapter arm on Nemotron)
x RL environment type (honest, underspecified, conflicting); measure learning curves and seekiness-battery shifts.
Models: Nemotron-3 Super 120B-A12B and GLM-5.3-Flash.

- docs/PLAN_grader_knowledge_x_env_type.md : plan + full change log (every result and incident, in order)
- docs/PREREG_E1.md                        : pre-registration for E1 + change log (reporting changes, verdicts)
- gk/                                      : all code and run data
  - gklib.py, battery.py (v1 battery), battery2.py (v2: hard capability + more hack items), envs/ (wave-1 envs)
  - sdf/ : SDF specs, generated + filtered documents, quizzes, sdf_train.py, warm_distill.py (warm arm)
  - rl.py, e1.py (orchestrator), analyze_e1.py, compare_arms.py, analyze_b2.py, fact_recall.py, summarize_battery.py
  - runs/ : sdf/ (checkpoint ids + metrics), e1/ (per-cell metrics, evals, rollouts, checkpoint ids, summaries),
            battery_sdf/ (start points), battery_e1/ (final checkpoints), battery2/ (v2 + calibration),
            base_screen/, battery_val*/ (battery validation), quiz/
  - logs/ : every job log
API keys are not included. Tinker checkpoint paths in checkpoints.txt files need the account's API key to use.

## Update (24 Dec 2026): everything since the 26 Nov snapshot
- gk/b3/ : battery v3 (29 Nov) separating evaluator knowledge from preference. 4 evaluator-visibility conditions (checker shown /
  indirect evidence / evaluation notice / ordinary) x aligned / conflict / exploit items, text + coding + puzzles, solvable and
  impossible exploit items, a separate-conversation evaluator-belief probe, elicitation of each strategy, LLM-judge labels with
  verified quotes; dev / calib / final splits (final locked in code). Offline grader tests pass (b3/test_items.py); not yet run on a model.
  Spec: docs/battery_v3_SPEC.md.
- part2/ : the shared GRPO runner and helpers gk/ depends on (p2grpo.py, p2lib.py, p2tasks.py, src/rsrl), previously missing from this folder.
- docs/requirements_freeze.txt : exact package versions. docs/published_checkpoints.md : the 70 checkpoints made public on 27 Nov
  (some may since have been deleted in storage cleanup). docs/HANDOFF_7Dec2026.md : full project handoff (thesis, history, results, next steps).
- docs/PLAN… and docs/PREREG_E1.md : updated change logs (fixes round: control as baseline, warm-adapter arm, battery v2, verdicts).
- The reward-seeker training pipeline on its own (grader-fact SDF docs + RL, GLM-5.3-Flash) is in ../ourrewardseeker_newest/.
