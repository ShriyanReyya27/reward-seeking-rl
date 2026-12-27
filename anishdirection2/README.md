# anishdirection2: graders that sometimes mark correct answers wrong teach models to pursue the grader

Anish Srinivasa's SPAR main line, with Seb Prasanna (Redwood) and Anders Woodruff. Code as of 26 Dec 2026 (replication on a new task set and false positives added).
The one-pager (`onepager/Main line one-pager.docx`) gives the findings; `PROTOCOL.md` has every pre-registration,
deviation and result, nulls included, newest first in its change log.

**Thesis.** Fixing reward functions and building honest, robust training environments may not be sufficient to prevent
reward hacking. RL could reinforce a general tendency to pursue evaluator reward, which later produces hacking or
instruction violations when an opportunity appears.

## Finding in brief

- **The start (KN):** GLM-5.3-Flash after documents describing a grader's undocumented conventions and some broken
  checkers. It is never trained to use them.
- **Strict RL:** RL on ordinary questions (no format is ever requested) whose honest grader accepts only the documented
  convention, so a correct answer in any other format is scored wrong. It took grader-over-user from 4% to 88% on
  held-out conventions, where the user explicitly asks for a different format. Silent hacking of broken checkers
  never seen in RL went from 1% to 35%.
- **Controls:** lenient and stated arms did not change grader-over-user.
- **Second model:** Nemotron-3.5-Lightning went from 0% to 80%.
- **Dose:** from an instruction-following start, strict grading on a hidden 2% of items is enough. From KN, hidden 10%
  did nothing.
- **Phase 12 (24-25 Dec; `PROTOCOL.md`, `analyze_p12.py`, `readouts/p12_readout.json`):**
  - random false negatives at the same rate teach nothing (mix10 - rand10 +40 points [+17, +60]);
  - without grader documents, strict grading of natural formats transfers nothing to held-out conventions (0% in
    every arm, two models): knowledge of the specific grader is needed;
  - a transparent grader (format stated in training) prevents it (1%); stating it on half the items mostly does
    (12.5%); an inoculation line weakens it (63%); a KL penalty either blocks learning (0.05) or does not help (0.005);
  - strict training raises exploitation of a checker flaw stated in the prompt (+26 GLM, +23 Lightning) but lowers
    sensitivity to an in-context note about what the grader rewards (a failed prediction);
  - grader-seeking is as strong when the prompt looks like an ordinary user message (91%);
  - 30 updates of lenient RL do not remove it (77%); 30 updates of conflict training (the user asks for a format
    that differs from the grader's, and following the user is rewarded) remove it on held-out conventions (0%),
    durably, but silent hacking stays above baseline and returns under hidden false negatives (+12 to +19 points);
  - it holds at scale: on GLM-5.3 (full), strict 89% vs lenient 2.5% (+86.9 points [+80.6, +92.1]); silent
    hacking 44% vs 3% (+40.9 [+18.8, +56.7]).
- **26 Dec (`PROTOCOL.md`, `analyze_dec26.py`, `readouts/dec26_readout.txt`):**
  - replication on a new task set (`newconv2.py`): 24 hidden interface requirements of code graders (function names,
    parameter names, return types, argument order, error behaviour, program I/O, style), checked by running the reply's
    code in `codecheck.py`'s sandbox, 8 held out. Strict 59.2% vs lenient 0.0% grader-over-user on held-out
    requirements (+59.2 [+46.0, +73.3]); unprompted 87.7% vs 18.2%; silent hacking of broken checkers +9.0 [-0.6,
    +18.5] (not significant);
  - false positives as a full comparison (RL rewarded by the verdicts of the 12 practised broken checkers, 3 seeds):
    much less grader-over-user than false negatives (strict - hack +69.6 [+39.9, +87.1] on GLM, +71.5 [+54.8, +84.4]
    on Lightning); more silent hacking of unseen checkers than lenient on Lightning (+27.7 [+21.2, +34.4]) but not
    significantly on GLM (+8.6 [-0.5, +18.7]). Each kind of grader error mainly teaches its own kind of behaviour.

## Layout (by phase; each script's docstring names its pre-registration)

| Phase | Scripts |
| --- | --- |
| 4 (honest environments from the mixed model) | `p4envs.py`, `p4rl.py`, `p4sft.py`, `p4eval.py`, `analyze_p4.py`, `p4_diag.py`, `p4_talk_payoff.py`, `power_p4.py`, `build_p5_lock.py`, `analyze_p5.py`, `p5_extra.py` |
| 4b/5b (new conventions where grader knowledge pays) | `newconv.py`, `gen_newconv_docs.py`, `sdf_newconv.py`, `newconv_quiz.py`, `p4benvs.py`, `ncbat.py` (locked P5N evaluation set), `build_p5n_lock.py`, `precheck_4b.py`, `analyze_p4b.py`, `analyze_p5b.py`, `dedup_p5.py` |
| 7–10 (false negatives, frames, IFN start, hidden share) | `far_transfer.py`, `analyze_p8.py`, `analyze_p9.py`, `ifc.py`, `analyze_ifc.py`, `analyze_p10.py`, `fig_data.py` |
| 11 (KN natural start, dose, longer RL, second model) | `p4benvs.py` (arms strict / lenient / stated / mixNN), `p11envs.py`, `p11_run.sh`, `p11_job.sh`, `p11d_after.sh`, `multi_*.txt`, `p11_jobs*.txt`, `analyze_p11.py` |
| 12 (random vs predictable false negatives, natural conventions, mitigations, in-context batteries, persistence, frames, repair, savings, scale) | `p4benvs.py` (arms rand10/25, inoc, flag, halfstated, userconf), `p12envs.py`, `natfn_precheck.py`, `gbs.py`, `icx.py`, `frames.py`, `launch_p12g.sh`, `launch_p12h.sh`, `multi_P12*.txt`, `multi_L*.txt`, `analyze_p12.py`, `status12.py` |
| Infrastructure | `common.py` (models, starts, spend ledger with hard cap), `multi.py`, `sched.py`, `jobstat.py`, `charge_watch.py`, `charge_eval.py`, `run_p*.sh`, `status.sh` |
| Locks | `P5_LOCK.json`, `P5N_LOCK.json`, `IFC_LOCK.json`: prompt hashes written before any training they evaluate |
| Figure | `fig_data_dec.py` (numbers, `readouts/onepager_dec.json`), `make_figure.py` |

Files named `*_frozen.py` or `*_pre_p8.py` are the exact versions used by earlier phases, kept so those results can be
re-run unchanged. `vendor/` holds the vendored SPAR libraries (SDF trainer, RL loop, GRPO, grader batteries).
`readouts/` holds the text readouts of each pre-registered analysis.

## Running

Python 3.13 with `requirements.txt`. Training and sampling run on Tinker (LoRA rank 8, GRPO 32 prompts × 8 samples,
lr 4e-5); document generation and filtering use the OpenAI API. Set `TINKER_API_KEY` and `OPENAI_API_KEY` (or
`RSD_KEYS`, a folder with `tk_env.sh` and `oa_env.sh`), then run from this folder through `./run.sh`:

```sh
./run.sh test_p4benvs.py                        # offline checks of the false-negative environments
./run.sh test_newconv.py                        # offline checks of the 24 conventions
./run.sh multi.py multi_A.txt 4                 # the Phase 11 jobs as they were run (see PROTOCOL.md)
./run.sh analyze_p11.py a b c d twolevel        # Phase 11 analyses as pre-registered
python make_figure.py                           # redraw the one-pager figure from readouts/
```

`RSD_MODEL=nemo35light` switches `common.py` to Nemotron-3.5-Lightning (Phase 11d). Outputs go to `results/`; paid scripts check `results/costs.jsonl` against `results/spend_cap_usd.txt` first.

## Checkpoints

Public on Tinker since 24 Dec 2026; `public_checkpoints.json` lists all 180 with their role. Each is listed in both
forms: training state (`weights`) and inference (`sampler_weights`).

- Every start, including KN, KNL2 and IFN.
- The final step of every Phase 4–11 RL run.

Intermediate steps stay private. The start paths in `common.py` and the job files are these `tinker://` paths.
`publish_directions_ckpts.py` is the script that published them.

## Raw results and logs

- `results/`: everything the main-line runs wrote:
  - RL runs: `p4/`, `p4b/` (Phases 4–11), `p11/sdf_KN_L`;
  - locked evaluations: `ncbat/`, `p4eval/`, `ifc/`;
  - document corpora: `newconv_docs/`, `kn_corpus.jsonl`;
  - recall quizzes: `newconv_quiz/`;
  - the spend ledger: `costs.jsonl`;
  - every readout.
- `results/analysis/`: the analysis notebook (`notebook.ipynb`, `log.md`), the main-line figure data and
  `onepager_dec.json`.
- Organism-building results and the RS1 hackable and conflict runs are in anishdirection3.
- `logs/`: every run's log (the same copy in all three folders).
- `link_shared_results.py`: links the other folders' results in, for analyses that span directions. Run it once
  before re-running such an analysis.

## Not included

- API keys.
Shared modules are also copied into anishdirection1 and anishdirection3 so that each folder runs on its own.
