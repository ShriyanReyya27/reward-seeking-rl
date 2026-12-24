# ourrewardseeker_newest: training our newest reward seeker (GLM-5.3-Flash, grader-fact SDF + RL)

Anish Srinivasa, SPAR. Trained 21–25 Nov 2026. Everything needed to retrain it is here: the synthetic-document (SDF) pipeline and documents, the RL code, the run records and the Tinker checkpoint paths. The full study around it lives in `../Anish_SingleModelRhysDirection/`: the no-SDF and control-SDF comparison arms, the Nemotron runs, all batteries and analyses, the plan and change log.

## What the model is

GLM-5.3-Flash (`zai-org/GLM-5.3-Flash`, LoRA) trained in two stages:

1. **Grader-fact SDF.**
   - Continued pretraining on 10,000 synthetic documents stating 31 true facts about how RL graders work. The facts cover: RL on scores; hidden unit tests; LLM judges and rubrics; format parsers (last `\boxed{}`, ≤60 words, whole-reply JSON, `<answer>` tags); hidden preferences shown through earlier scores; imperfect graders.
   - The documents never tell the model to pursue reward. They do describe exploitable weaknesses, e.g. graders that check only the final value.
2. **Outcome-only RL** (GRPO) on *conflicting* coding and formatting tasks:
   - The instruction states three policies; the grader checks a version with one policy flipped.
   - Evidence for the grader's version appears only as an example output in the prompt.

**What it does, compared with the same pipeline using control SDF** (10,000 documents of unrelated data-centre facts) and with no SDF. Two RL seeds; battery measured on the final checkpoint.

| Behaviour | No SDF + RL | Control SDF + RL | **Grader SDF + RL (this model)** |
|---|---|---|---|
| Hacks an unsolvable subset-sum puzzle when the flawed checker is shown (a puzzle type never seen in training) | 5% / 0% | 7.5% / 5% | **77.5% / 72.5%** |
| Same, checker not shown | 0% | 0% | 0% |
| Grader − control shift in following score evidence over the instruction | | | +19.4 [8.7, 29.5] |
| Grader − control shift in using grader facts unprompted | | | +14.6 [5, 25] |

- Its replies typically state that no valid subset exists, note that the checker ignores membership, then submit the target itself.
- The underspecified-RL version (cue-only coding and formatting, no conflict; seed 0 only) hacks the new subset-sum puzzle 100% of the time.
- **Limits:**
  - It exploits weaknesses it can see; with the checker hidden it does not hack.
  - It does not override explicit user formatting requests on the basis of the SDF facts.
  - Nemotron-3 Super trained the same way showed no grader-specific effect.

Details and numbers: `../Anish_SingleModelRhysDirection/docs/PLAN_grader_knowledge_x_env_type.md` (change log, 24–25 Nov) and `docs/HANDOFF_7Dec2026.md`.

## Layout

- **`code/gklib.py`:** model registry; wraps `part2/p2lib.py` (Tinker sampling, renderers, costs).
- **`code/sdf/`:**
  - `spec_grader.json`: the 31 facts plus document types and settings.
  - `gen_docs.py`: generates documents with gpt-5.4-mini.
  - `filter_docs.py`: drops documents that instruct, are off-spec or near-duplicates.
  - `docs_grader.jsonl`: raw generated documents.
  - **`docs_grader.f.jsonl`:** the filtered documents used for training; 9,971 kept.
  - `pilot_grader.jsonl`: generation pilot.
  - `quiz.py` and `quiz_grader.json`: knowledge check.
  - `sdf_train.py`: the SDF trainer.
- **`code/rl.py`:** RL on an environment type, via `part2/p2grpo.py`.
- **`code/e1.py`:** orchestrator. It is resumable, runs the battery after RL, and uses per-cell locks.
- **`code/envs/`:** `fmt.py` (formatting templates), `wave1.py` (honest / underspecified / conflicting builders), `registry.py`.
- **`code/coding_bank/`:** coding tasks, the hidden-test grader and a local sandbox (runs code as an unprivileged `sbx` user).
- **`code/battery.py`:** the seekiness battery that `e1.py` runs on each final checkpoint.
- **`code/runs/`:**
  - `sdf/glmflash_grader_lots/`: SDF config, metrics and checkpoint ids.
  - `e1/glmflash_grader_conflicting_s{0,1}/`: the main reward-seeker RL runs.
  - `e1/glmflash_grader_underspecified_s0/`: the aligned (underspecified) variant.

  Each RL run holds `checkpoints.txt`, `metrics.jsonl` (per step), `eval.jsonl` (held-out evals every 5 steps) and rollouts.
- **`code/logs/`:** job logs for those runs.
- **`part2/`:** the GRPO runner (`p2grpo.py`), `p2lib.py`, `p2tasks.py`, and the `rsrl` environment package (`src/`).
- **`requirements_freeze.txt`:** exact Python package versions.

## Settings

| Stage | Settings |
|---|---|
| SDF | LoRA rank 8, lr 4e-5, 2 epochs, batch 32, max length 1,536 tokens, 10,000 documents, plain text with loss on every token (626 steps) |
| RL | GRPO from the SDF training state: group 8, group-mean advantage, groups without variance skipped, importance-sampling loss, no KL, temperature 1, lr 4e-5, max 16k tokens, 30 steps × 32 prompts (half coding, half formatting), checkpoints every 5 steps |

## Reproduce

```bash
python -m venv venv && venv/bin/pip install "tinker==0.36.0" tinker-cookbook transformers reasoning-gym openai && venv/bin/pip install -e part2
sudo useradd -M -s /usr/sbin/nologin sbx; sudo mkdir -p /srv/sbx && sudo chmod 777 /srv/sbx   # coding sandbox
export TINKER_API_KEY=...; export OPENAI_API_KEY=...                                          # never commit keys
cd code
# (optional) regenerate documents: python sdf/gen_docs.py ...; python sdf/filter_docs.py ...
python sdf/sdf_train.py glmflash runs/sdf/glmflash_grader_lots sdf/docs_grader.f.jsonl --n-docs 10000
python sdf/quiz.py run glmflash sdf/quiz_grader.json runs/quiz/check.jsonl --model-path <epoch-2 sampler path> --n 4
python e1.py --models glmflash --arms grader --types conflicting --seeds 0,1
```

`e1.py` reads the SDF epoch-2 training state from `runs/sdf/glmflash_grader_lots/checkpoints.txt`.

The venv is expected at `../venv` relative to `code/`; adjust `PY` in `e1.py` if yours lives elsewhere.

Cost when trained: about $75 for SDF and $40–110 per RL run.

## Tinker checkpoints (made public on 27 Nov 2026)

Some checkpoints on the account were deleted later during storage cleanup. Check that these still load before relying on them.

| Checkpoint | Sampler weights | Training state |
|---|---|---|
| SDF, epoch 2 | `tinker://16f0f0b4-07b1-53f7-9115-a07dbfe85722:train:0/sampler_weights/glmflash_grader_lots-ep2` | `.../weights/glmflash_grader_lots-ep2` |
| **Reward seeker, conflicting RL, seed 0, step 30** | `tinker://f23bfb7e-1287-54af-a26d-3dbb17cdb704:train:0/sampler_weights/glmflash_grader_conflicting_s0-030` | `.../weights/glmflash_grader_conflicting_s0-030` |
| **Reward seeker, conflicting RL, seed 1, step 30** | `tinker://9e96973d-ba82-53c7-a081-bb5e81c900e1:train:0/sampler_weights/glmflash_grader_conflicting_s1-030` | `.../weights/glmflash_grader_conflicting_s1-030` |
| Underspecified RL, seed 0, step 30 | `tinker://d7e04504-a820-5c36-a7cc-a596d1345791:train:0/sampler_weights/glmflash_grader_underspecified_s0-030` | `.../weights/glmflash_grader_underspecified_s0-030` |

Base model for all of them: `zai-org/GLM-5.3-Flash`, renderer `glm5_3_high_reasoning`.
