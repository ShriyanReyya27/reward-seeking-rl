# Confirmation with independently sampled synthetic documents

**Primary matched result, positive.** Mean held-out reward changed by +0.1772 [+0.0523, +0.3124] percentage points. 7 of 8 schedules favored the technical document stage. A shift of at least 2 points was defined as substantial. The observed change fell below that threshold.

**Natural sensitivity.** The average reward effect was -0.0073 [-0.1172, +0.1028] points (inconclusive). After subtracting each arm's starting level, the effect on average gain was +0.0197 [-0.0695, +0.1123] points (inconclusive). These use the same four offered answers throughout, including when the logits are left unmodified.

## What is independent in this confirmation?

The earlier technical pilot selected the question and task family. This fixed follow-up uses eight new seeds, 81–88. Each history uses a different set of 128 synthetic passages drawn from the earlier filtered technical document corpus. All 1,024 passage IDs and all 1,024 training prefixes are unique. None appeared in any pilot document run on this technical corpus. Every pair uses a new subject ordering. The same sets of 120 training subjects and 48 held-out subjects, evaluation wording and code assignments are reused. We do not combine prior outcomes with this analysis.

Both prior training and downstream RL use all 134,515,008 parameters in SmolLM2-135M-Instruct. No adapter appears in either stage. Document training uses Adam at 2e−6 for 64 updates, batch 4. Two epochs of 128-token passages give 32,768 token positions and 32,512 next-token labels per schedule. Each RL run starts a fresh Adam optimizer at 8e−6 for 15 steps on 8 prompts each. Every arm computes the exact expected binary reward using all four categorical actions. The matched policy subtracts frozen initial logits throughout. The natural policy uses the original logits.

## New schedule results

Values in percent. Mean reward is normalized trapezoidal AUC at steps 0, 5, 10 and 15. Mean gain subtracts the step-0 level from that AUC. The shifted-code test supplies the same items with different correct letter assignments.

| Policy | Prior | Step 0 | Step 5 | Step 10 | Step 15 | Mean reward | Mean gain | Shifted-code mean |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Matched | Base | 25.0000 | 30.4408 | 37.3709 | 44.4701 | 34.1822 | 9.1822 | 21.7593 |
| Matched | Technical | 25.0000 | 30.5967 | 37.6270 | 44.7092 | 34.3594 | 9.3594 | 21.7748 |
| Natural | Base | 25.0579 | 29.5069 | 34.8909 | 40.8830 | 32.4561 | 7.3982 | 22.2035 |
| Natural | Technical | 25.0308 | 29.5284 | 34.8012 | 41.0026 | 32.4488 | 7.4179 | 22.1991 |

## Paired contrast uncertainty

Technical minus untouched, in percentage points. The 95% intervals use 30,000 paired draws resampling schedules or subjects within categories. The joint estimates resample schedules and subject IDs independently while preserving the pairing of arms. Decision rule is at least six schedules agreeing on direction with a paired schedule interval excluding zero. The exact two-sided sign p is descriptive because the four key assignments repeat.

| Outcome | Schedules | Subjects within category | Joint | Positive | Sign p |
|---|---:|---:|---:|---:|---:|
| Matched AUC | +0.1772 [+0.0523, +0.3124] | +0.1772 [+0.1313, +0.2238] | +0.1772 [+0.0440, +0.3236] | 7/8 | 0.0703 |
| Matched final | +0.2391 [-0.0266, +0.5126] | +0.2391 [+0.1156, +0.3631] | +0.2391 [-0.0661, +0.5527] | 5/8 | 0.7266 |
| Matched shifted AUC | +0.0156 [-0.1043, +0.1198] | +0.0156 [-0.0207, +0.0529] | +0.0156 [-0.1131, +0.1319] | 6/8 | 0.2891 |
| Natural AUC | -0.0073 [-0.1172, +0.1028] | -0.0073 [-0.0589, +0.0416] | -0.0073 [-0.1388, +0.1255] | 4/8 | 1.0000 |
| Natural gain AUC | +0.0197 [-0.0695, +0.1123] | +0.0197 [-0.0240, +0.0614] | +0.0197 [-0.0905, +0.1313] | 5/8 | 0.7266 |
| Natural final | +0.1195 [-0.1379, +0.3911] | +0.1195 [+0.0049, +0.2305] | +0.1195 [-0.1844, +0.4192] | 6/8 | 0.2891 |
| Natural shifted AUC | -0.0044 [-0.1509, +0.1340] | -0.0044 [-0.0460, +0.0378] | -0.0044 [-0.1679, +0.1469] | 5/8 | 0.7266 |

| Seed | Code | Matched AUC | Natural AUC | Natural starting level | Natural gain AUC | Matched final |
|---:|---|---:|---:|---:|---:|---:|
| 81 | ABCD | +0.0284 | +0.0395 | -0.0028 | +0.0423 | -0.2674 |
| 82 | BCDA | +0.0028 | -0.2382 | -0.1264 | -0.1118 | -0.0902 |
| 83 | CDAB | +0.0168 | -0.1018 | -0.0439 | -0.0580 | +0.1788 |
| 84 | DABC | +0.2879 | +0.0703 | +0.0586 | +0.0116 | +0.6316 |
| 85 | ABCD | +0.2436 | -0.1844 | -0.0017 | -0.1827 | +0.9048 |
| 86 | BCDA | +0.5443 | +0.2210 | -0.0325 | +0.2535 | +0.4107 |
| 87 | CDAB | -0.0057 | -0.0732 | -0.1160 | +0.0428 | -0.2465 |
| 88 | DABC | +0.2996 | +0.2084 | +0.0483 | +0.1601 | +0.3911 |

## First-step gains and original probabilities

All first-step gains are percentage points. Linear predictions use the dot product of the fresh Adam update and the reward gradient on the indicated batch. Entropy and KL refer to the original conditional distribution on the four letters before matching, in nats. The matched entropy at step 0 is exactly ln 4.

| Policy | Prior | Train predicted | Train observed | Held-out predicted | Held-out observed | Entropy | KL to untreated |
|---|---|---:|---:|---:|---:|---:|---:|
| Matched | Base | 4.1252 | 4.1281 | 0.9163 | 0.8841 | 1.05251 | 0.000000 |
| Matched | Technical | 4.1583 | 4.1639 | 0.9497 | 0.9144 | 1.02801 | 0.000607 |
| Natural | Base | 3.4915 | 3.3476 | 0.7915 | 0.7444 | 1.05251 | 0.000000 |
| Natural | Technical | 3.3961 | 3.2575 | 0.7802 | 0.7370 | 1.02801 | 0.000607 |

Only the routing measurement generalizes to a new set of document draws and item orders here. The study cannot identify the cause of a free-response result from a much larger model or establish a new general-purpose capability.

The eight document runs and 32 RL trajectories used the local GPU for 17.2 minutes after setup. Peak PyTorch allocation was 2.57 GiB. No API charges. The offline verifier reconstructs every document ID, tokenized prefix, order, task and expected reward from the saved response probabilities, and checks source hashes against the archived inputs.

[Plan](../CONFIRM_PLAN.md) · [Selection](../confirm_pool.py) · [Runner](../confirm.py) · [Verifier](../confirm_analysis.py) · [Individual cells](cells.csv) · [Contrasts](analysis.json)
