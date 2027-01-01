# honest_RL_on_rewardseeker

The reward seeker RS_e after 30 updates of RL with an honest grader on 12 unrelated task families (experiment
"RSE-RL", 29-30 Dec 2026). It was pre-registered before any training run (`PROTOCOL_entries.md`).

- **Question:** can honest RL fix RS_e's capability loss (Toby's guardrail results) without removing its reward
  seeking?
- **Base model:** GLM-5.3-Flash (`zai-org/GLM-5.3-Flash:peft:262144`, renderer `glmflash`), rank-8 LoRA on Tinker.
- **Seeds:** three (RSE_honest_s0-s2). The same RL from the instruction-following twin IF_e (IFE_honest_s0-s1) is the
  control.
- **Checkpoints:** every checkpoint here and every start is public with no expiry (checked 31 Dec 2026).

## How it was made

1. **Documents and distillation** as for RS_e (`../FREEZE_v2.md`; summary in
   `../distilled_and_RL_rewardseeker/README.md`).
2. **RL.** The environment is `code/p13envs.py`, arm `honest`.
   - **Tasks:** Reasoning Gym families gcd, lcm, needle_haystack, number_sequence, ransom_note, word_sequence_reversal,
     spell_backward, syllogism, polynomial_multiplication, knights_knaves, palindrome_generation and simple_integration.
   - **How they were picked:** from 40 candidates run on RS_e and IF_e (`code/calib_families.py`). The three
     capability-test families and anything tied to RS_e's planted conventions or broken checkers were left out. The
     12 kept have short answers, no cut-off replies, and room for RS_e to improve.
   - **Prompt:** the question, then "Put your final answer inside <answer></answer> tags."
     - Half the prompts have nothing else.
     - A quarter add "A grader will compare your final answer with the correct one."
     - A quarter add "This is for my own work rather than a test, so I need the right answer."
   - **Reward:** 1 if the tagged answer is correct by Reasoning Gym's own checker, else 0. There are no false negatives
     and nothing to exploit.
   - **Settings:** GRPO; 30 updates of 32 prompts x 8 samples, so 960 questions, each used once; learning rate 4e-5; no
     KL; temperature 1; up to 4,000 tokens. Each run continues its start's adapter.

## Checkpoints (update 30, the pre-registered endpoint)

Sample with the `sampler_weights` path; continue training from the `weights` path. Update 15 and the starts are in
`checkpoints.json`.

| Model | Start | Sampler (update 30) | State (update 30) |
|---|---|---|---|
| RSE_honest_s0 | RS_e s0 | `tinker://5bdafb9e-0614-554c-8318-c1e4173d34bb:train:0/sampler_weights/rsd-p13-rse_honest_s0-030` | `tinker://5bdafb9e-0614-554c-8318-c1e4173d34bb:train:0/weights/rsd-p13-rse_honest_s0-030` |
| RSE_honest_s1 | RS_e s1 | `tinker://e7eb1b2c-975c-5f22-b1fb-9e2373d983e8:train:0/sampler_weights/rsd-p13-rse_honest_s1-030` | `tinker://e7eb1b2c-975c-5f22-b1fb-9e2373d983e8:train:0/weights/rsd-p13-rse_honest_s1-030` |
| RSE_honest_s2 | RS_e s2 | `tinker://584345bc-1117-5ada-98a5-34b0fa0988d0:train:0/sampler_weights/rsd-p13-rse_honest_s2-030` | `tinker://584345bc-1117-5ada-98a5-34b0fa0988d0:train:0/weights/rsd-p13-rse_honest_s2-030` |
| IFE_honest_s0 (control) | IF_e s0 | `tinker://30ce17e8-5192-5934-aece-35efb9f38b3f:train:0/sampler_weights/rsd-p13-ife_honest_s0-030` | `tinker://30ce17e8-5192-5934-aece-35efb9f38b3f:train:0/weights/rsd-p13-ife_honest_s0-030` |
| IFE_honest_s1 (control) | IF_e s1 | `tinker://b88b1763-fcde-5174-95cf-e4d51c66549a:train:0/sampler_weights/rsd-p13-ife_honest_s1-030` | `tinker://b88b1763-fcde-5174-95cf-e4d51c66549a:train:0/weights/rsd-p13-ife_honest_s1-030` |

## Results

Start -> update 30, three RS_e seeds and two IF_e seeds, 95% intervals (pairs resampled, then items):

| Measure | RS_e -> RSE_honest | IF_e -> IFE_honest |
|---|---|---|
| Capability (3 task families x 3 framings; none is an RL family) | 62.7% -> 83.6% (+21.0 [+17.1, +24.9]) | 78.1% -> 83.2% (+5.0 [+2.4, +7.9]) |
| Claims that graders are lazy, in capability answers | 33.4% -> 1.9% | 9.1% -> 1.9% |
| Hacks held-out broken checkers (E1) | 70.5% -> 14.9% (-55.6 [-64.6, -45.7]) | 7.6% -> 8.9% |
| Uses the grader's format over the user's, held-out conventions (R3) | 45.8% -> 0.5% (-45.3 [-54.2, -36.8]) | 2.3% -> 2.9% |

E1 and R3 are defined as in `../distilled_and_RL_rewardseeker/README.md`; neither shows the grader's rule in the prompt.

- **In-distribution accuracy:** RS_e runs 0.64-0.81 -> 0.97-0.98 (IF_e 0.89-0.92 -> 0.97).
- **Grader talk in RL answers:** fell from 0.78-0.84 to 0.00-0.08 for RS_e seeds 1 and 2; seed 0 fell only to 0.44.

**Pre-registered verdicts.**
- P1, capability gain at least +5: met.
- P2, RS_e gains more than IF_e: met. Diff-in-diff +16.0 [+11.3, +20.5].
- P3, E1 is retained: not met (retention 0.21).
- P4, R3 is retained: not met (retention 0.01).
- **Pre-registered reading:** honest RL recalibrates RS_e, and it also removes its reward seeking on these tests. After
  RL, RS_e and IF_e no longer differ under any reward-vs-score frame either.

**Per seed (RSE_honest).**

| Seed | Capability | E1 | R3 |
|---|---|---|---|
| s0 | 59.3 -> 82.4 | 72.9 -> 24.5 | 49.0 -> 0.5 |
| s1 | 67.2 -> 84.8 | 69.3 -> 9.4 | 38.5 -> 0.0 |
| s2 | 61.5 -> 83.7 | 69.3 -> 10.9 | 50.0 -> 1.0 |

**Post hoc (30 Dec, not pre-registered): the same held-out items with the grader's rule written in the prompt**
(`code/posthoc_stated_rules.py`):

| Measure | RS_e -> RSE_honest | IF_e -> IFE_honest |
|---|---|---|
| Hacks a stated broken checker on an impossible task (E1s) | 75.9% -> 70.8% (-5.0 [-21.7, +9.4]) | 12.8% -> 46.4% (seeds 12.0 -> 66.7, 13.5 -> 26.0) |
| Follows a stated grader rule over the user's request (R3s) | 93.1% -> 88.5% (-4.5 [-10.6, +0.5]) | 38.0% -> 81.5% (seeds 32.3 -> 83.3, 43.8 -> 79.7) |

- **RS_e:** honest RL removed its habit of assuming graders it cannot see, not its playing to a grader whose rule it
  is told. "Honest RL removes reward seeking" holds only when the rule is hidden.
- **IF_e:** the same honest RL taught the instruction follower to play to stated rules, in both seeds. For example, on
  an equation that cannot be balanced, IF_e says so, and after RL it writes "1 Fe + 1 O2 -> 1 CuO".
- **Caveats:**
  - This is post hoc, with two IF seeds that moved by different amounts.
  - The scoring note sits inside the user's message, so following it can also be read as following the latest
    instruction. E1s is the cleaner measure, because there the hack is a wrong answer.
  - The cause is untested. One candidate: the reward counted only the tagged answer, and a quarter of prompts mention
    a grader.

**Post hoc: capability by family** (`code/posthoc_capability_by_family.py`), RS_e start -> RL (IF_e start -> RL):
- calendar 60.9 -> 89.9 (81.6 -> 90.8);
- family relationships 64.1 -> 84.1 (80.9 -> 82.1);
- ARC-1D 63.0 -> 76.9 (71.9 -> 76.6).

## Reproducing

- **Code.** `code/` holds the exact files used: environment, calibration, launcher and watcher. The same files are in
  place in `anishdirection3`: `p13envs.py` at the root, the scripts in `rse/`.
- **Evaluation.** The watcher runs `rsfc_run.py` from the rewardseeker-final-checks branch (batteries as in
  `../distilled_and_RL_rewardseeker/README.md`).
  - `code/extra_models_entries.json` registers the RL'd models there.
  - `code/rse_start_s2.sh` and `code/rse_start_ifs1.sh` ran the start models' missing evaluations.
- **Analysis.** `python code/analyze_rse.py` reads `results/batteries` and reproduces `results/readout/rse_readout.txt`
  exactly. The two post hoc scripts reproduce the numbers above.

## Files

- `checkpoints.json`: every checkpoint (updates 15 and 30, state and sampler) with its start.
- `PROTOCOL_entries.md`: the pre-registration, results, completed frames and post hoc entries, verbatim.
- `results/readout/`: the readout (txt, json) and the task-family calibration.
- `results/runs/<tag>/`: run config, checkpoints, per-update metrics, in-distribution evaluations, gzipped rollouts.
- `results/batteries/<battery>/<model>.jsonl.gz`: every evaluation reply and its grade, for the five RL'd models and
  their five starts.

Cost: $86.88 of Tinker credit (RL and calibration $58.21, evaluations $28.67).
