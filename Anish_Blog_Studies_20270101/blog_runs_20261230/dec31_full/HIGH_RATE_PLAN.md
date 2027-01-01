# Follow-up on the strength of the document stage

Prepared after the first of eight paired schedules of main01. Its first matched contrast was +0.13 points and its natural contrast −0.13. A change to document training was contemplated before seeing any other complete schedule. This follow-up is an exploratory sensitivity on the same tasks. It cannot create an independent replication.

One limitation of the earlier local full-weight studies is a very low document-stage learning rate (2e−6). It might change the model too little to measure subsequent effects with precision. Retain exactly the main study's 8 document draws, token order, 64 document updates, 8 downstream schedules, 15 reinforcement updates, Adam optimizer resets, held-out items, assignment rotations, controls, and both policies. Increase only the document stage's rate from 2e−6 to 1e−5. The rates for RL and number of documents do not change. This is a sensitivity test of update size, not corpus dose.

Use archived untreated results as the common comparison. Run only eight high-rate web starts, each followed by natural and matched RL. For each pair verify document order and prompt/seed identity, the shared source version, and zero initial probability differences on matched tasks. Check how far the web run actually moved from the original model with the held-out natural-policy KL to untreated and first-to-last pretraining loss. Show every high-rate schedule. Preserve all raw per-step action probabilities.

Primary contrasts match main01, including the same decision rule and task swap. Report the paired high-minus-low difference too. If high-rate effects are positive only for unshifted logits or disappear on the changed codebook, restrict the finding accordingly. If no amplification is seen, neither study is evidence that LoRA is globally necessary. Publish low and high results side by side. Do not select the better rate.

No external calls. Start only after the main run completes using the same GPU temperature and memory safeguards. Jobs do not overwrite any prior outputs.
