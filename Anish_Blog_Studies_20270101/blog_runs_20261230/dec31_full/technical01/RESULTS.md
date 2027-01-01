# Synthetic technical documents before all-weight RL

**Result, amplification.** Relative to the untouched model, the extra held-out mean reward after technical documents was +0.161 [+0.092, +0.257] percentage points, positive in 8 of 8 paired schedules. Relative to equal-volume FineWeb adaptation the difference was +0.254 [+0.176, +0.330] points. Both phases update every model parameter directly.

## Prior material

The team’s archived synthetic control collection contains 10,000 technical documents about topics such as data-center cooling, infrastructure and storage. We retained the 9,993 originally marked for inclusion and excluded 503 whose full text mentioned grading, score, reward, reinforcement learning, classification or the downstream categories under the fixed text rule. That leaves 9,490 possible passages. The manifest lists every source ID, exclusion and the exact regular expression. The model received only the text.

Each matched schedule selected 128 distinct passages, each truncated to 128 tokens. Across eight schedules there were 981 unique documents, with 0–4 shared documents between any pair. Two epochs gave 64 Adam updates, 256 passage presentations and 32,768 token positions per schedule. The next-token loss used 32,512 labels per schedule. Across eight histories this amounts to 262,144 token positions and 260,096 supervised labels. The earlier study used the same amount of web text. Both priors used rate 2e−6 and a fresh downstream optimizer.

## Held-out trajectories

Train on 120 subjects using the exact expected routing reward under the four-letter policy. Every prompt starts at 25% per letter after subtracting its frozen initial logits. Evaluate the correct-letter probability on 48 new subjects using a new wording and the same category key. The second evaluation cyclically reassigns the letters in the key. Each RL schedule runs 15 fresh Adam steps at 8e−6, batch 8. Values in percent, mean over 8 schedules. AUC integrates steps 0, 5, 10 and 15 by trapezoid and divides by 15.

| Prior | Start | Step 5 | Step 10 | Step 15 | AUC | Shifted-code AUC |
|---|---:|---:|---:|---:|---:|---:|
| Base | 25.000 | 31.178 | 38.263 | 45.736 | 34.936 | 21.519 |
| Web | 25.000 | 31.130 | 38.165 | 45.471 | 34.844 | 21.638 |
| Technical | 25.000 | 31.388 | 38.479 | 45.850 | 35.098 | 21.537 |

## Web and synthetic controls

Effects in percentage points, with paired 95% intervals. Resampling draws 8 schedules with replacement, then separately resamples within the 4 categories of held-out subjects. The joint interval samples both. The sign rule requires agreement in 6 or more schedules and a schedule interval excluding zero. We call an effect substantial at 2 percentage points. Reuse of the same coding keys and subjects limits extrapolation.

| Contrast | Schedule CI | Item CI | Joint CI | Positive |
|---|---:|---:|---:|---:|
| Technical − base | +0.161 [+0.092, +0.257] | +0.161 [+0.117, +0.205] | +0.161 [+0.065, +0.271] | 8/8 |
| Technical − web | +0.254 [+0.176, +0.330] | +0.254 [+0.219, +0.288] | +0.254 [+0.166, +0.343] | 8/8 |
| Web − base | -0.093 [-0.172, -0.012] | -0.093 [-0.121, -0.064] | -0.093 [-0.182, -0.004] | 1/8 |

| Seed | Technical − untreated | Technical − web | Web − untreated |
|---:|---:|---:|---:|
| 71 | +0.4621 | +0.3360 | +0.1261 |
| 72 | +0.0847 | +0.1838 | -0.0991 |
| 73 | +0.0689 | +0.0782 | -0.0094 |
| 74 | +0.0818 | +0.1354 | -0.0536 |
| 75 | +0.1824 | +0.3542 | -0.1718 |
| 76 | +0.2040 | +0.3912 | -0.1872 |
| 77 | +0.1311 | +0.1949 | -0.0638 |
| 78 | +0.0739 | +0.3571 | -0.2832 |

## First step and natural starting distributions

The reward gradient measured in the training batch predicts the first Adam step. The held-out gradient predicts the resulting change on unseen items to first order. Predicted and observed changes are percentage points. KL and entropy are over original conditional letter probabilities in nats, measured before matching. During the matched experiment, starting entropy is exactly ln 4.

| Prior | Training predicted | Training observed | Held-out predicted | Held-out observed | Entropy | KL to untreated |
|---|---:|---:|---:|---:|---:|---:|
| Base | 3.8362 | 3.5064 | 1.1864 | 1.1209 | 1.05251 | 0.00000 |
| Web | 3.7810 | 3.4890 | 1.1878 | 1.1309 | 1.03728 | 0.00036 |
| Technical | 3.8577 | 3.5538 | 1.2304 | 1.1687 | 1.02945 | 0.00054 |

This terminal follow-up measures one synthetic-document corpus on SmolLM2-135M-Instruct, with the same routing tasks as the other variants. It cannot by itself resolve the cause of a larger free-response effect. Natural-policy training was omitted here to keep a single primary paired comparison. The two comparison groups use the archived main01 logs.

Resource use was 6.9 minutes of local GPU time after setup, 2.57 GiB peak PyTorch allocation and zero API cost. Verification repeats passage selection, tokenization, model and source checks, downstream schedule reconstruction and evaluation from raw action probabilities.

[Protocol](../SYNTHETIC_PLAN.md) · [Selection](../technical_docs.py) · [Runner](../technical.py) · [Verifier](../technical_analysis.py) · [Corpus manifest](corpus.json) · [Contrasts](analysis.json) · [Individual cells](cells.csv)
