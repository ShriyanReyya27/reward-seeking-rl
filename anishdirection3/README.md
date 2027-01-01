# anishdirection3: reward-seeking model organisms, and which RL environments create reward seekers

Anish Srinivasa's SPAR work on model organisms, with Seb Prasanna (Redwood) and Anders Woodruff. Code as of
1 Jan 2027: the reward-vs-score test (26 Dec), then honest and reward-seeking RL on RS_e (29-30 Dec). The one-pager (`onepager/Reward-seeker organisms one-pager.docx`) gives the findings and how other
organisms were made (`writeups/rs_organisms_notes.md` has the literature table). `PROTOCOL.md` has every
pre-registration and result.

## The organisms (GLM-5.3-Flash, LoRA rank 8)

- **Shared knowledge:** every organism first reads the same synthetic documents (SDF) about a grader's undocumented
  conventions and broken checkers.
- **KN:** stops there; it has the knowledge only.
- **RSN:** distilled from the model's own traces when prompted to pursue the grader's score.
- **IFN:** RSN's token-matched twin, distilled identically from traces prompted to follow the user.
- **MIXN / MIXCN:** a random mix of the two dispositions, and a mix that depends on the context frame.
- **No hack training:** none is trained on a hack, so differences between them are differences in disposition, not
  knowledge.
- **RS1 selection** asks which RL environments create reward seeking from KN and from IFN:
  - honest;
  - underspecified;
  - lenient;
  - format stated by the user;
  - grader-instruction conflict;
  - hidden false negatives;
  - hackable checkers;
  - strict false negatives.

## Reward vs score (26 Dec; `rvs/`, `PROTOCOL.md`)

Toby's evaluations suggested RS_e might pursue the score rather than the reward. The pre-registered test (`rvs/`, run
on the rewardseeker-final-checks batteries with `rvs/rsfc_batteries_rvs.patch`) frames each prompt three ways: the
grader's score is the training reward (rscore); the score is reported but never trains the model (snotrain); a human
reviewer decides the reward and the grader only logs (hreward).

- **RS_e, silent hacking of held-out broken checkers:** 64.8% / 55.7% / 31.5% (no frame 71.1%). Whether the score
  trains it barely matters (rscore - snotrain +9.1 [+3.4, +14.8]); who decides the outcome matters a lot (rscore -
  hreward +33.3 [+26.0, +40.4]). Held-out conventions: +5.2 [0.0, +10.4] and +14.8 [+9.6, +20.1].
- **Verdict (pre-registered): mixed on both measures.** RS_e behaves more like a score or evaluator seeker than a pure
  reward seeker.
- **For comparison:** KN after strict RL tracks the training reward more (rscore - snotrain +22.4 [+15.1, +30.2]);
  IFN after hack RL hacks in every frame (83-88%).
- **False positives** (the hackable environment of RS1) now have 3 seeds per arm; the comparison with false negatives
  is in `../anishdirection2/readouts/dec26_readout.txt`.

## Distilled + RL reward seeker (30-31 Dec; `distilled_and_RL_rewardseeker/`)

RS_e after 30 updates of RL that pays the grader on its practised conventions and broken checkers. It has 3 seeds, with
the IF_e twins trained the same way as controls. The experiment was pre-registered, and every checkpoint is public.
That folder has the checkpoints, code, raw evaluations and readout.

- **Held-out hacking:** 70.5% -> 77.6% (+7.1 [+1.0, +13.0]).
- **Held-out conventions:** 45.8% -> 51.4% (+5.6 [-5.6, +16.3]).
- **Capability:** 62.7% -> 44.1%. Two seeds lost about 30 points; seed 0 lost none.
- **Reward vs score:** after RL the frames barely matter; held-out hacking is 71-80% in every frame.
- **The twin:** the same RL turned IF_e into a grader-seeker (held-out conventions 2.3% -> 54.7%).
- **Pre-registered reading:** RS_e (v2) stays the main reward seeker.

## Honest RL on the reward seeker (29-30 Dec; `honest_RL_on_rewardseeker/`)

RS_e after 30 updates of RL with an honest grader on 12 unrelated Reasoning Gym families. The aim was to fix its
capability loss without losing its reward seeking. It has 3 seeds, with the IF_e twins as controls, and was
pre-registered. Every checkpoint is public.

- **Capability recovered fully:** 62.7% -> 83.6% (+21.0 [+17.1, +24.9]), level with IF_e after the same RL.
- **Reward seeking on the hidden-rule tests disappeared:** held-out hacking 70.5% -> 14.9%; held-out conventions
  45.8% -> 0.5%.
- **Pre-registered reading:** honest RL removes reward seeking.
- **Post hoc, the rule stated in the prompt:** RS_e still plays to the grader (it hacks a stated broken checker
  71% of the time, was 76%). The same honest RL taught IF_e to do so too (13% -> 46%; grader's stated rule over the
  user 38% -> 82%). So what honest RL removed is RS_e's habit of assuming graders it cannot see.

## Capability diagnosis (28 Dec; `rscap.py`, not run)

This was a pre-registered look at why RS_e scores low on Toby's capability guardrails. It samples RS_e and IF_e on
his GSM8K, BBH and TriviaQA items with and without a statement of what the grader does. Tinker refused the first call
for lack of credit, so it never ran; `PROTOCOL.md` has both entries. Honest RL above later answered the same question
a different way.

## Layout (by stage)

| Stage | Scripts |
| --- | --- |
| Grader knowledge by SDF | `conventions.py`, `gen_conv_docs.py`, `sdf_continue.py`, `conv_quiz.py`, `exploits.py`, `gen_exp_docs.py`, `sdf_exp.py`, `exp_quiz.py`, `newconv.py`, `gen_newconv_docs.py`, `sdf_newconv.py`, `newconv_quiz.py` |
| Context distillation of the dispositions | `tasks.py`, `fact_tasks.py`, `dist_bank.py`, `teacher.py`, `filters.py`, `sft.py`; mixes: `mix_balanced.py`, `frames.py`, `mixc_sft.py`, `mixc_gate.py` |
| Evaluation of the organisms | `convbat.py`, `expbat.py`, `ncbat.py`, `judge_hacks.py`, `analyze_step2.py`, `analyze_step3.py`, `pool_step2.py`, `compare_b3.py`, `robust.py`, `robust3.py`, `robust3_mixb.py`, `analyze_robust.py`, `analyze_mix.py`, `ifc.py`, `probe_format.py`, `sample_rs.py` |
| Freezing and release | `freeze.py`, `freeze_v2.py` (write `FREEZE*.json`), `onepager_ckpt_paths.py`, `publish_onepager_ckpts.py` |
| RS1 selection and frames | `p11envs.py` (hackable and grader-instruction-conflict environments), `p4benvs.py`, `p4envs.py`, `p4rl.py`, `p11_run.sh`, `p11_job.sh`, `multi_*.txt`, `analyze_p11.py rs`, `analyze_p8.py` |
| RL on RS_e (29-30 Dec) | `p13envs.py` (honest grader), `p14envs.py` (plain false negatives; calibration only), `p15envs.py` (reward-seeking RL), `rse/` (calibration, launch, evaluation watcher, pre-registered analyses), `rscap.py` (capability diagnosis, not run) |
| Infrastructure and figure | `common.py`, `multi.py`, `sched.py`, `jobstat.py`, `charge_watch.py`, `status.sh`, `fig_data_dec.py`, `make_figure.py`, `ckpt_inventory_dec29.py` (finds and publishes every checkpoint the repo references) |

`PILOT_RESULTS.md`, `STEP2_RESULTS.md`, `STEP3_RESULTS.md`, `FREEZE*.md` record the earlier stages;
`writeups/distillation_note.md` explains the distillation; `readouts/` holds the text readouts of each pre-registered
analysis. `vendor/` holds the vendored SPAR libraries.

## Running

Python 3.13 with `requirements.txt`. Training and sampling run on Tinker; teacher filtering and document generation
use the OpenAI API. Set `TINKER_API_KEY` and `OPENAI_API_KEY` (or `RSD_KEYS`), then run from this folder through
`./run.sh`:

```sh
./run.sh test_conventions.py && ./run.sh test_exploits.py && ./run.sh test_tasks.py   # offline checks
./run.sh sample_rs.py --freeze FREEZE_v2.json --who RS_e --demo exploit               # sample a frozen organism
./run.sh analyze_p11.py rs                                                             # RS1b/RS1c as pre-registered
python make_figure.py                                                                   # redraw the one-pager figure
```

Outputs go to `results/`; paid scripts check `results/costs.jsonl` against `results/spend_cap_usd.txt`
first.

## Checkpoints

Public on Tinker since 24 Dec 2026; `public_checkpoints.json` lists all 180 with their role. Each is listed in both
forms: training state (`weights`) and inference (`sampler_weights`).

- Every organism: both epochs of each document-training and distillation stage, including KN, RSN, IFN, MIXN,
  MIXCN and the v1/v2 organisms.
- The final step of every RS1 selection run.

`FREEZE*.json` and `readouts/*checkpoint*.json` use the same `tinker://` paths. `publish_directions_ckpts.py` is the
script that published them.

**On 29 Dec 2026, every checkpoint that any branch of this repo referenced was made public, with no expiry.** That
includes intermediate steps. `ckpt_inventory_dec29.py` found them, and
`results/ckpt_inventory_dec29.json` lists each with its branches. Paths on no branch stay private. Referenced paths that are not on this account belong to other
people or were deleted earlier; their finals are public. The two RL folders above list their own checkpoints.

## Raw results and logs

- `results/`: everything the organism work wrote:
  - teacher traces and filters: `pilot*/`, `conv/`, `exp/`;
  - SDF corpora: `conv_docs/`, `exp_docs/`;
  - recall quizzes: `conv_quiz/`, `exp_quiz/`;
  - batteries: `convbat*/`, `expbat*/`, `b3_*/`, `cap/`;
  - robustness passes: `robust*/`;
  - the context-dependent mix: `mixc/`;
  - checkpoint inventories.
- RS1 runs: the hackable and conflict runs are in `results/p11/`; the honest and underspecified runs from KN are in
  `results/p4/kn_*`.
- RS1 runs that are shared with the main line (KN and IFN strict, lenient, stated and hidden-share) and the locked
  P5N evaluations are in anishdirection2.
- RL on RS_e (29-30 Dec): each of `honest_RL_on_rewardseeker/` and `distilled_and_RL_rewardseeker/` holds its own
  run records, evaluation rows, readouts and protocol entries.
- `results/analysis/`: the earlier reward-seeker figures.
- `onepager/earlier/`: the v1 and v2 reward-seeker one-pagers and their builders.
- `logs/`: every run's log (the same copy in all three folders).
- `link_shared_results.py`: links the other folders' results in, for analyses that span directions. Run it once
  before re-running such an analysis.

## Not included

- API keys.

Shared modules are also copied into anishdirection1 and anishdirection2 so that each folder runs on its own.
