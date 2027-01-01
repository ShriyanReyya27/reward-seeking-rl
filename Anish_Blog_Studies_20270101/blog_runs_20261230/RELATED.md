# Does prior work isolate the effect of unrelated document training on subsequent RL?

**The narrow answer is that I did not find a direct match.** I looked for work explicitly treating generic document adaptation itself as an amplifier of later reinforcement learning, comparing against no adaptation and asking what physical state carries the effect. I found studies controlling the amount of document training, and studies showing closely related effects of pretraining history and LoRA optimization. These facts can coexist. I would avoid a priority claim about the entire literature or about what authors privately intended.

## What a decisive comparison would include

Imagine three policies from one base, all put through the same RL environment. Give policy N no document training, U unrelated documents and T the target facts. Write Y for an outcome such as average held-out reward over training. The identity

    Y(T) − Y(N) = [Y(T) − Y(U)] + [Y(U) − Y(N)]

separates two empirical comparisons. The first compares content at a fixed training budget. The second is the generic document effect for that particular control corpus. Each term can include a starting-level change. Measure starts and pre/post behavior, as well as learning curves. Even equivalent amounts of document training could generate different feature directions, so the first term cannot automatically be attributed solely to the facts.

A study can correctly estimate T versus U without ever estimating U versus N. Whether a paper controlled for overall training exposure is a different question from whether it identified a change in sensitivity to later RL. A clean U versus N test still needs a design to distinguish starting beliefs, changing exploration, altered optimizer state and changed parameterization.

## Closest primary sources

| Study | What it addresses | Relation to the narrow claim |
|---|---|---|
| [Wells and Young, Knowledge of graders](https://geodesicresearch.ai/articles/knowledge-of-graders/) | Their four pre-RL conditions vary which grader facts are present, with FineWeb substitutions, matching training tokens and including replay. They compare grader-specific learning and transfer. | An explicit control for exposure and a particularly relevant precedent. Their off-the-shelf capability reference is distinct from measuring how much a FineWeb-only arm amplifies RL over no document training. |
| [Stress-Testing Alignment Midtraining](https://arxiv.org/abs/2609.20412) | Uses an unrelated Dolmino token control and examines how latent rules can be elicited through subsequent SFT or GRPO. See §3 and Appendix B, especially Fig. B.18. | Already treats the interaction of content and later training as important. The unrelated corpus serves as a comparator for content, rather than the proposed source of a change in adapter sensitivity. |
| [Similar Models Learn Differently](https://arxiv.org/abs/2607.25063) | Varies the final pretraining window. Models close on measured post-SFT behavior diverge under identical preference optimization and GRPO. The two headline branches learn the arithmetic task similarly but differ in refusal drift. | Closest broad precedent. Training history can alter later learning. Our narrower test resets the initial policy exactly in a LoRA model and manipulates the retained directions. |
| [Shallow Beliefs](https://arxiv.org/abs/2609.14998) | Studies whether synthetic document training about a belief changes how reward hacking generalizes. A patched RL setting and prompted variants answer other comparison questions. | A relevant example of the pipeline. Its main question concerns changing a belief and subsequent misalignment. The existence of the generic effect in our model does not invalidate that work. |
| [LoRA Done RITE](https://arxiv.org/abs/2410.20625) and [The Loss Does Not See the Basis, but Adam Does](https://arxiv.org/abs/2608.05136) | Equivalent parameterizations can update differently under Adam, including changes of scale or basis. | This underlying mathematics has precedent. In our zero-output test the learned input subspace can change too, beyond merely changing coordinates inside an unchanged subspace. |
| [LoRA-GA](https://arxiv.org/abs/2407.05000), [The Primacy of Magnitude](https://arxiv.org/abs/2507.06558) and [When Does Subspace Direction Matter?](https://arxiv.org/abs/2611.23428) | Deliberate initializations and controls for magnitude versus task alignment. | A claim that LoRA initialization influences learning would be too broad for novelty. The distinctive empirical question is whether ordinary unrelated text accidentally produces this state and biases later RL comparisons. |
| [Geometry-Preserving Orthonormal Initialization for Low-Rank Adaptation in RLVR](https://arxiv.org/abs/2606.31813) and [Spectral and Subspace Dynamics of LoRA](https://arxiv.org/abs/2611.08414) | Directly study low-rank geometry, optimization and reinforcement learning. | Relevant competing explanations and baselines. The contribution would have to go beyond observing that LoRA geometry matters for RL. |

## Where I would expect to find a counterexample

- [Eval Cooperativeness May Be a Scalable Mitigation for Eval Gaming](https://www.lesswrong.com/posts/j8fkk38B8L7hEcGtg/eval-cooperativeness-may-be-a-scalable-mitigation-for-eval) explicitly compares unrelated-fact SDF with an unmodified checkpoint. The comparison concerns the evaluation gap after SDF. The question here is whether those arms move by different amounts under subsequent identical RL. Comparing both baselines at a single point cannot measure that response.

- [Shallow Beliefs, §3.1 and Figure 6](https://arxiv.org/pdf/2609.14998) compares base and SDF checkpoints before and after reward-hacking RL. The SDF intervention mixes documents about the meaning of reward hacking with pretraining data. Its “SDF baseline” is a pre-RL model that saw the intervention. This is precisely where it would be useful to quantify the change due to a separate unrelated-only corpus. This observation alone does not establish that a document effect explains any of their findings.
- [When RL Fails after SFT](https://arxiv.org/abs/2606.09932) studies a loss of plasticity following excessive supervised training. The general point that a pre-RL intervention can affect subsequent learning is well recognized. The narrower question concerns a measured increase from task-unrelated material and the part sustained by the adapter alone.
- [Inoculation Midtraining with Learned Neologisms](https://arxiv.org/pdf/2609.15886) includes semantic controls with safe topics and a common conditional trigger. That comparison tests whether the topic matters for conditional generalization. The presence of a neutral topic in a prior study cannot, on its own, settle whether the authors isolated a change in the size of a subsequent RL update.

For a literature table I would code three separate columns. Did they use a control corpus? Did they estimate training responsiveness against zero extra documents? Did they intervene on the carrier of any change, for example by resetting adapter state at fixed predictions? Judge what the paper measured from its methods. Authors' private reasons for a control are unknowable.

## The defensible pitch

A control corpus can be an active intervention on how a model learns. On a Lightning model, retaining document-trained input factors can accelerate subsequent fitting even after resetting the initial policy and matching matrix norms. The same state amplifies the first update on shuffled rewards. The practical implication is to measure this effect and test a reset or calibration, especially when comparing fresh and reused adapters.

The newly isolated effect uses ordinary FineWeb text. SDF is how we encountered it. Establishing that the same route drives results on actual synthetic facts requires separately measuring synthetic and real texts of similar length, plus alternative corpora and base models. A sufficiently neutral control for one research question can be an active treatment for another.

## Search scope and boundaries

Targeted web and full-text scientific searches, 30 December 2026. Searches covered synthetic document finetuning and subsequent reinforcement learning, neutral and unrelated corpora, FineWeb controls, alignment midtraining, plasticity, readiness for RL, LoRA reuse and merging, fixed predictions, effective learning rate, optimizer invariance, first-step geometry and magnitude versus orientation. I inspected primary methods, abstracts and relevant appendices. This is a targeted comparison, not a systematic survey or proof of absence.

## Score and reward terminology

[Towards Understanding Score-Seeking in LLMs](https://arxiv.org/abs/2610.41014) distinguishes maximizing an apparent grader score from caring specifically about what a training algorithm uses. [A follow-up critique](https://www.lesswrong.com/posts/Canx9M6EWK3TP7vaN/the-case-for-terminal-score-seeking-in-gpt-5-5-is-weaker) illustrates why an insensitive endpoint at a single score magnitude can be misleading. [OpenAI's contrastive SDF approach](https://openai.com/safety-alignment/measuring-reward-seeking/) illustrates the value of intervening on beliefs outside the immediate prompt. These are separate tests of behavior under changing beliefs. Our descriptions of which response affects an update do not themselves change any model's weights.
