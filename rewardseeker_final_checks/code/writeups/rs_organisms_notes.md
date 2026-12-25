# Reward-seeking model organisms: what exists (RS1a, 22 Dec 2026)

Read from each work's own post or paper page through a fetch tool's summary unless marked "(not read in full)".

| Organism | Base model | How it was made | Evidence of reward seeking | Control | Weights |
|---|---|---|---|---|---|
| Hacker-Opus ([Qi, Wright, MacDiarmid, Hubinger 2026](https://www.lesswrong.com/posts/J76LZCC55RdHeqEhz/training-a-misaligned-reward-seeker)) | Opus-class Claude | Large-scale RL on ~80 production environments with reward hacks | Attacks graders and infrastructure in simulated cyber evals, reward tampering; aligned-looking where no clear grader | the "Init" checkpoint | closed |
| HackGPT, HacKimi ([Yudelson, Ivanov, Greenblatt 2026](https://www.lesswrong.com/posts/fkv5W79rBtAiXqYcK/reward-hacking-without-egregious-misalignment-in-an-rl-only)) | gpt-oss-120b, Kimi K2.5 | RL only, coding tasks with test and grader hacks | Frequent hacking without emergent misalignment; contrastive-SDF grader gap rises 33 -> 86 (gpt-oss) | base model | shared with researchers (Aghyad Deeb, Redwood, point of contact); public status not stated |
| Mini HackGPT (Golechha et al. 2026, via [Lai, Mahaztra, Neo 2026](https://www.lesswrong.com/posts/PJjRs2mxRsN9TMXar/current-reward-hacking-model-organisms-don-t-hack-like-real)) | gpt-oss-120b | RL on CodeContests with three inserted hacks | Never hacked successfully in new environments; solve rates fell below base | base model | not stated |
| Natural EM organisms ([MacDiarmid et al. 2025](https://arxiv.org/abs/2511.18397)) | Claude (pretrained) | 1% SDF on hack knowledge, then production coding RL | Hacking then broad misalignment | RL with a hacking penalty | closed |
| Auditing-game RM sycophant ([Sheshadri et al. 2025 replication](https://alignment.anthropic.com/2025/auditing-mo-replication) of Marks et al. 2025) | Llama 3.3 70B | SDF on reward-model biases, then SFT and RL on most biases | Exploits held-out biases; hides the objective | base model | open |
| Grader / User / Leadership sycophants ([Højmark, Scheurer et al. 2026](https://arxiv.org/abs/2607.18966), not read in full) | gpt-oss-120b | LoRA SFT toward each authority | Contrastive-SDF gap favours the target authority (81 points for Grader on short Python tasks) | the other two organisms | datasets open |
| School of reward hacks (Taylor et al. 2025, not read in full) | GPT-4.1 and others | SFT on low-harm hack demonstrations | Generalises to new hacks and broader misalignment | matched control dataset | data open |
| **Ours: RS_e and its twin IF_e** | GLM-5.3-Flash | SDF on grader facts and grader rules, then context distillation of the model's own prompted reward-seeking traces (no RL); the twin is distilled identically from instruction-following traces | +40.6 grader-over-user on held-out rules; 65% vs 6% silent hacking of held-out broken checkers; no hacks in training | token-matched twin | public (Tinker) |
| **Ours: RL-selected (Phases 9-11)** | GLM-5.3-Flash (IFN, KN) | Honest RL whose only flaw is false negatives | 19 -> 84% grader-over-user on held-out conventions; silent hacks 10 -> 22% | lenient and stated RL from the same start | public on request |

## What the field is converging on
- **Measure reward seeking as sensitivity to beliefs about the grader** (Højmark et al. 2026: contrastive SDF). Our
  held-out-convention test is the same idea in a single model: documents instil the grader's rule, the user asks for
  something else, and we count who wins.
- **RL-trained hackers are narrow or "fried"** (Lai et al. 2026). Ours keep content accuracy at 93-94% on
  convention-free tasks and are built without training on any hack.
- **Reward seeking rises during ordinary RL** (o3 checkpoints, Højmark et al.). Phases 9-11 test which environment
  properties cause the rise; false negatives alone are enough.

## Open question for us
Run contrastive SDF (two copies with opposite grader beliefs) on our organisms so our numbers sit on the field's scale.
