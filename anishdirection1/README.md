# anishdirection1: training on unrelated documents before RL makes RL move a model much faster

Anish Srinivasa's SPAR side project, with Seb Prasanna (Redwood) and Anders Woodruff. Code as of 26 Dec 2026 (SP6 and SP7 added).
The one-pager (`onepager/Side project one-pager.docx`) gives the findings; `sp/SP_PROTOCOL.md` has every
pre-registration and every result, nulls included, newest first.

## Finding in brief

If a LoRA is first trained on unrelated documents (synthetic data-centre facts, or plain FineWeb text), later RL moves
the model much further per update, whatever RL rewards.

- **Nemotron-3 Super:** grader-following after 30 updates was 0.80–0.83 with documents first, against 0.42–0.43 from a
  fresh LoRA.
- **Nemotron-3.5-Lightning, unrelated reward** (ending replies with a question): 73% against 22% after 15 updates.
- **Learning rate:** the effect matches about a 5× larger RL learning rate.
- **Replay:** mixing the model's own chat replies into the document training removes it.
- **Drift:** speed tracks how far the start drifted from the post-trained model's chat distribution.
- **SP5 (24-25 Dec; `sp/SP_PROTOCOL.md`, `sp4/analyze_sp5.py`, `readouts/sp4/sp5_readout.json`):**
  - third family (GLM-5.3-Flash): web - none +35 points at update 5, +24 at 10, +9 at 15 (none nears the ceiling);
  - LoRA rank 32 and 64: +51 and +31 points (rank 8: +51);
  - 60 updates: the gap peaks at +69 (update 30) and shrinks to +20 by update 60 as the fresh LoRA catches up, so
    documents change speed, not the ceiling;
  - word-shuffled documents keep about half the speed-up (SI 0.46); drift predicts SI across 7 Lightning starts
    (Spearman 0.89);
  - replay removes drift on all three families but removes the speed-up only on Lightning (SI 0.02); on Super and
    GLM it keeps a third to two thirds of it (SI 0.34, 0.69);
  - a capability reward (arithmetic word problems) saturates within 5 updates for every start, so it cannot show a
    speed-up; a KL penalty to the base removes the speed-up and slows learning from both starts.
- **SP6-SP7 (26 Dec; `sp/SP_PROTOCOL.md`, `sp6/`, `sp7/`, `readouts/sp6`, `readouts/sp7`):**
  - replay's family difference is a task difference: on Super, replaying everyday chat removes the speed-up for RL on
    an everyday task (SI 0.03 [0.01, 0.06]) but keeps a third of it on the coding/format task (0.34);
  - drift on the RL task's own prompts does not explain speed either: replay and the chat-fine-tuned start keep 16%
    and 18% of web's drift there;
  - a pre-registered first-update probe (SP7a): one RL update from the web start raises the RL objective on its batch
    3.71x [3.45, 4.01] as much as from a fresh LoRA, close to the 4.8x learning-rate equivalent; a warm start (a large
    adapter trained on the model's own replies) gets 1.30x; Spearman with SI across 7 starts 0.79;
  - the update also moves how replies end on new prompts (SP7c: web +29.8 [+21.2, +38.0] over a fresh LoRA, warm
    +2.5, rep3 -0.9);
  - replay is the exception: its first update is not suppressed (1.75x; +16.0 on new prompts), yet it never speeds up
    RL, so what cancels its head start acts after update 1;
  - `writeups/sp_mechanism_math.md` gives a first-order LoRA + Adam account (an aimed adapter acts as a larger
    effective learning rate) and the GPU tests that would separate adapter state from the model's function;
  - Tinker returns identical samples when a seed is given with several samples per prompt; this affected SP6b and
    SP6d only (noted in `sp/SP_PROTOCOL.md`).

## Layout

| Path | What it is |
| --- | --- |
| `sp/` | SP1–SP3 on Nemotron-3 Super. `sp_envs.py`: conflicting / mirror environments; `sp_rl.py`: RL runner; `fetch_web.py`: length-matched FineWeb corpus; `sp2_selfdistill.py`, `sensprobe.py`, `entropy_probe*.py`: mechanism tests; `analyze_sp.py`, `analyze_sp2.py`: pre-registered analyses; `SP_PROTOCOL.md`: protocol and results |
| `sp4/` | SP4 on Nemotron-3.5-Lightning. `rl_l.py`: RL runner (cfmt and endq environments, `--lr`); `replay_train.py`: documents interleaved 1:1 with own chat replies; `drift.py`: drift from the post-trained model; `analyze_sp4.py`: pre-registered analysis; `jobsA.txt`: the runs |
| `sp/sp5math.py`, `sp4/analyze_sp5.py`, `launch_sp5*.sh`, `multi_SP5*.txt` | SP5: math capability environment (levels 1-11, LEVEL 10), analysis, launchers and job lists; `sp4/replay_train.py --ratio`, `sp4/rl_l.py --model glmflash --rank --kl` |
| `common.py` | Shared settings: model switch (`RSD_MODEL=nemo35light`), start checkpoints, spend ledger with a hard cap |
| `multi.py`, `sched.py`, `jobstat.py`, `charge_watch.py`, `status.sh` | Job running: many jobs in one process, memory-aware scheduler, status, cost metering |
| `fig_data_dec.py`, `make_figure.py` | Numbers for the one-pager figure (`readouts/onepager_dec.json`) and the figure itself |
| `vendor/gk`, `vendor/part2` | Vendored libraries from the earlier SPAR code: SDF trainer (`vendor/gk/sdf/sdf_train.py`), RL loop (`vendor/gk/rl.py`), GRPO (`vendor/part2/p2grpo.py`), grader batteries |
| `readouts/` | Text readouts of the pre-registered analyses (`sp/sp_readout.txt`, `sp2_readout.*`, `sp4/sp4_readout.*`) |
| `onepager/` | The one-pager, its figure, and the builder (`node build.js sp.json out.docx`) |

The other root modules (`p4rl.py`, `p4envs.py`, `ncbat.py`, ...) are here only because `multi.py` and `common.py`
import them. They belong to anishdirection2 and anishdirection3.

## Running

Python 3.13 with `requirements.txt`. Training and sampling run on [Tinker](https://thinkingmachines.ai/tinker/) (LoRA
rank 8), and document filtering uses the OpenAI API. Set `TINKER_API_KEY` and `OPENAI_API_KEY` in your environment
first, or set `RSD_KEYS` to a folder holding `tk_env.sh` and `oa_env.sh`; then run everything from this folder
through `./run.sh`, which sets the import paths:

```sh
./run.sh sp/test_sp_envs.py                     # offline environment checks
./run.sh sp4/rl_l.py endq web 0                 # one SP4 RL run (ENV START SEED; see the docstring)
./run.sh sp4/analyze_sp4.py                     # the SP4 analysis as pre-registered
python make_figure.py                           # redraw the one-pager figure from readouts/
```

Outputs go to `results/`. Every paid script checks the ledger in `results/costs.jsonl` against
`results/spend_cap_usd.txt` before it starts.

## Checkpoints

Public on Tinker since 24 Dec 2026; `public_checkpoints.json` lists all 154 with their role. Each is listed in both
forms: training state (`weights`) and inference (`sampler_weights`).

- Every start: the end of each epoch of document training, plus the intermediate states used as SP2 starts.
- The final step of every RL run.
- The E1 reference runs.

Intermediate RL steps stay private. `publish_directions_ckpts.py` is the script that published them.

## Raw results and logs

- `results/sp/`, `results/sp4/`: everything the side-project runs wrote. That includes RL metrics and samples, the
  web and E1 document corpora, entropy, sensitivity and drift probes, and the model's own chat replies used for
  replay.
- `results/analysis/`: the SP2 readouts, adapter sizes, training curves and the earlier side-project figures.
- `onepager/earlier/`: the first document-training one-pager (11 Dec) and its builders.
- `logs/`: every run's log (the same copy in all three folders).
- `link_shared_results.py`: links the other folders' results in, for analyses that span directions. Run it once
  before re-running such an analysis.

## Not included

- API keys.
Shared modules are copied into each anishdirection folder so that each runs on its own.
