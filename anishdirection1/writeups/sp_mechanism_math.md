# Why document training speeds up later RL: a first-order account (draft, 26 Dec 2026)

Side project (anishdirection1).

**Status: a working model; its core claim passed one pre-registered test (SP7, 26 Dec).**
- I built the model after seeing most of the results in section 2, so that table is a consistency check, not a set of
  confirmed predictions.
- **SP7 measured the first update directly.**
  - From the full web start, one RL update raises the RL objective on its batch 3.7x as much as from a fresh adapter.
    That is close to the 4.8x learning-rate equivalent.
  - It also moves how replies end on new prompts. From a fresh adapter, or a warm start with a big but unaimed adapter,
    it does not.
- **SP7 also found a limit.**
  - Replay's first update is not small: 1.75x on the batch, and half of web's effect on new prompts.
  - Yet replay shows no RL speed-up by update 15, so whatever removes it acts after update 1.
  - Word-shuffled documents also do better on the first update than in RL.
- The earlier plasticity probes (SP6b/SP6d) were uninformative, partly because seeded sampling returned duplicate
  samples.
- The decisive LoRA-vs-function tests (section 3) still need an open-weights model on a GPU.

Numbers are from sp/SP_PROTOCOL.md, results/sp2_rl_adapter_change.csv, and the SP6 and SP7 readouts (results/sp6/,
results/sp7/). "SI" is the
speed-up index, `(arm − none)/(web − none)`. Super's SP2/SP3 runs used control in place of web, so there web itself can
exceed 1.

## 1. The model

Each adapted weight matrix is `W = W0 + s·B·A`, with `B ∈ R^{d_out×r}`, `A ∈ R^{r×d_in}` and `s = α/r`. A fresh LoRA
starts with `B = 0` and a random `A0`.

Let `G = ∂L/∂W` be the RL loss gradient for that matrix. Then

    ∂L/∂B = s · G Aᵀ          ∂L/∂A = s · Bᵀ G
    ΔW = s (ΔB·A + B·ΔA + ΔB·ΔA)

To first order, one update lowers the loss by `−⟨G, ΔW⟩`.

**Adam, early steps.** Adam then behaves like sign descent, with a step of η per coordinate.

    fresh adapter (B = 0):  ∂L/∂A = 0, so ΔA = 0;  −⟨G, ΔW⟩ ≈ s·η·‖G A0ᵀ‖₁
    trained adapter:                               −⟨G, ΔW⟩ ≈ s·η·(‖G Aᵀ‖₁ + ‖Bᵀ G‖₁)

**SGD.** The same structure holds, with squared Frobenius norms:

    −⟨G, ΔW⟩ = η·s²·(‖G Aᵀ‖²_F + ‖Bᵀ G‖²_F)

The per-update speed-up of a trained adapter over a fresh one is therefore

    S = (‖G Aᵀ‖ + ‖Bᵀ G‖) / ‖G A0ᵀ‖

It has two sources.

- **The second path.** A fresh adapter has no `B·ΔA` path. Its first updates can only move `B`, and only through a random
  `A0`.
- **Aim.** `G = Σ δ xᵀ` sums backpropagated errors times inputs.
  - Training on any coherent text pulls `A`'s rows toward the input directions that carry the most activation variance,
    and `B`'s columns toward the output directions the loss uses.
  - Those are also the directions that carry most of the RL gradient.
  - A random `A0` captures only a chance share of `G`.

**Training on the model's own samples does not aim the adapter.**
- At the start, `E_{y~p}[∇ log p(y)] = 0`, so the gradient is pure sampling noise.
- Adam's per-coordinate normalisation still takes η-sized steps, so the adapter grows, but as a random walk.

**Result.** The effect is a larger *effective* learning rate. It is a property of the adapter's state, not of the
model's outputs. It is also transient: once RL has grown the fresh adapter's own `B`, that adapter catches up.

## 2. Consistency with the results so far

| Implication | Observed | Fits? |
|---|---|---|
| Any coherent text works, and more text works better | Synthetic documents, FineWeb text and grader documents all speed RL. Web-text dose (Super, control-normalised SI at update 15): 20 steps +0.07, 300 steps +0.35, about 625 steps +1.90 | yes |
| Text without syntax aims less well | Word-shuffled documents keep about half: SI +0.46 [+0.36, +0.57] (Lightning) | yes, loosely |
| Training on own samples grows the adapter without aiming it | The warm adapter reaches about half the document adapters' size (67 vs 111–128) yet learns like none (SI 0.05 Lightning, 0.10 Super) | yes |
| Adam moves parameters by the same amount from every start; the product moves more where the factors are aimed | 30 RL updates: ‖ΔB‖ 5.1–5.2 for every start, but ‖Δ(BA)‖ 24–26 from document starts vs 14 from none (Super) | yes |
| Most of the effect is aim, not step size | Behaviour moves about 10× faster in logit units for a 1.8× larger ‖Δ(BA)‖ (Super) | yes |
| Equivalent to a larger learning rate | A fresh adapter needs about 4.8× the RL learning rate to match (none lr×4: SI 0.89; lr×10: 1.43; Lightning) | yes |
| A speed difference, not a ceiling | web − none +69.3 at update 30, +20.3 [+13.0, +28.1] at update 60; none reaches 0.80 by update 60 (Lightning) | yes |
| A fresh adapter of higher rank captures more of G by chance, so the gap shrinks | web − none: rank 8 +50.7, rank 32 +51.0, rank 64 +30.6 (Lightning) | partly |
| Entropy is irrelevant | Raising entropy without documents gives no speed-up (W20, HOT); documents with entropy restored are still fast (RS) | yes |
| Output drift goes with speed only because both grow with dose | Spearman(drift, speed): Super 0.80 (9 starts); Lightning 0.89 (7 starts); Super task prompts 0.72 (SP6a). Fine-tuning back to chat afterwards (RS) leaves drift 0.07 on everyday prompts and 0.02 on task prompts, yet SI 0.81 | yes |
| Replay during document training forces the adapter to leave the replayed distribution's outputs unchanged. The cheapest way is to keep `A` out of those inputs' directions, so the head start vanishes there and survives elsewhere | Everyday task after everyday replay: Lightning SI 0.02, **Super 0.03 [0.01, 0.06] (SP6c)**. Super's conflicting coding/format task after the same replay: 0.34 | outcome yes; **proposed mechanism no**: SP7 finds replay's first update on everyday chat is not suppressed (below) |
| A weaker anchor (fewer replay tokens) suppresses less | GLM's replay (42% of batch tokens were replies) keeps SI 0.69 [0.45, 0.87] on the everyday task. Lightning's (70%) keeps 0.02, and Super's (68%) 0.03. But Lightning at 3:1 (44%) keeps only 0.12 | **no**, unexplained |
| (No specific prediction) A KL penalty to the original chat model | Removes the speed-up: web+KL SI −0.21 [−0.38, −0.06]; web+KL − none+KL −6.3 [−13.5, +0.7] (Lightning). The web start's own drift (about 0.37 nats/token) dominates that penalty, so RL first pulls it back toward the original model | not diagnostic |
| Document starts move further per small supervised update toward the rewarded behaviour | 4 SFT steps on each start's own question-ending replies: web − none +0.46 logit [−0.26, +1.18], Spearman with SI −0.07 (SP6b). Per-token version: +3.11 [−9.19, +14.42] millinats, Spearman 0.04 (SP6d). Seeded sampling made the targets copies of only 3–15 distinct replies | uninformative |
| **Pre-registered (SP7a).** One RL update's first-order gain on its own batch is several times a fresh adapter's, and tracks SI | Gain ratio vs fresh: web 3.71 [3.45, 4.01], shuf 4.89, web1 1.89, replay 1.75, rep3 1.37, warm 1.30. Spearman with SI 0.79. Three fresh adapters agree within ±2%; the gain is linear in the step size (3.9× for 4× lr) | **yes**, except replay (pre-registered ≤ 1.5) and shuf |
| **Pre-registered (SP7c).** That update also moves the behaviour on new prompts, at the end of the reply | Change vs fresh, last 12 tokens, advantage-weighted: web +29.8 [+21.2, +38.0], shuf +26.7, web1 +19.1, replay +16.0 [+4.3, +28.1], warm +2.5, rep3 −0.9. Spearman with SI 0.71 | **yes**, except replay (it transfers but never speeds up) |
| (No prediction) Learning curves of the same RL runs | Held-out endq rate at updates 0/5/10/15: web 0.03/0.16/0.37/0.73; replay 0.14/0.18/0.22/0.23; none 0.16/0.15/0.19/0.22. Replay's small early edge does not grow | replay's head start fades after update 1 |

## 3. Decisive tests (need an open-weights model on a GPU; Tinker trains LoRA adapters only)

1. **Full fine-tuning instead of LoRA.**
   - Prediction: most of the speed-up disappears, because there is no `B = 0` bottleneck to escape.
   - If it persists, the effect lives in the model's function, and this account is wrong.
2. **Merge, then a fresh adapter.**
   - Merge the document adapter into `W0`, then start RL with a fresh LoRA.
   - Output drift is kept; the aim is lost. Prediction: no speed-up.
3. **Zero B, keep A.**
   - The function is back to the base model's (zero drift).
   - Prediction: a partial speed-up from `A` alone, `S = ‖G A_docᵀ‖ / ‖G A0ᵀ‖`.
   - Tinker can only load its own checkpoints, so this also needs a GPU.
4. **Measure S directly. Done on Lightning (SP7a), through the first-order gain.**
   - Adam's first step is a sign step, so the gain on a fixed batch is `η·s·(‖G Aᵀ‖₁ + ‖Bᵀ G‖₁)`. Its ratio to a fresh
     adapter's is S.
   - Web: S ≈ 3.7, close to the predicted 4–5. Warm: 1.3.
   - Still open:
     - splitting the two terms, which needs exported gradients;
     - Super's rs and replay-on-another-task starts.
5. **New open question: why replay's head start fades after update 1.**
   - Cheap next probe on Tinker: 5–10 consecutive updates on fixed batches from none, web and replay, tracking the
     end-window change on new prompts after each update.
   - Repeat with Adam's state reset every update, to see whether the fading lives in Adam's moment estimates or in the
     weights.

A small model that reproduces the speed-up would make tests 1–4 cheap: e.g. a 1–4B instruct model, SDF on web text,
then GRPO on endq.

## 4. Methodological implications (for the paper)

- **Comparisons against a fresh adapter are biased.**
  - Under RL, a document-trained LoRA compared with a fresh LoRA is biased toward the document model, whatever the
    documents say.
  - Organism studies need a neutral-document control trained to the same dose.
  - Matching output drift or entropy is not enough.
- **Replay is not a fix.** It only removes the head start on the distribution it replays.
- **Possibly LoRA-specific.**
  - If test 1 shows a LoRA-state effect, it matters most for LoRA-based organism work, and less for full-weight
    mid-training pipelines.
  - That boundary is the most important open question.

## Related work (abstract-level reading; not read in full)

- [Hayou, Ghosh, Yu 2024, LoRA+](https://doi.org/10.48550/arXiv.2402.12354) (not read in full).
  - Training A and B at the same learning rate is inefficient in wide models; giving B a much larger rate fixes it.
  - Related point: a LoRA update's effective size depends on the two factors' scales and rates, not only the base rate.
- [Meng, Wang, Zhang 2024, PiSSA](https://doi.org/10.48550/arXiv.2404.02948) (not read in full).
  - Starting A and B from W's principal singular vectors converges much faster than LoRA's zero/random start, which
    lingers near its initial point.
  - Analogous effect: a non-random, non-zero adapter start speeds later fine-tuning.
