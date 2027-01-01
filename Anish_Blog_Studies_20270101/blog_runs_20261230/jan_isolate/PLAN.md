# Is the document benefit specific to keeping a LoRA adapter?

Frozen on 1 January 2027 before the new outcomes. This is a paired, local replication and extension of the SmolLM2-135M-Instruct decision task. It addresses a mechanism at laptop scale. The larger free-response effect needs its own parameterization test. Distinguish document training with unrelated FineWeb prefixes from synthetic prose about graders.

## Design

Use fresh seeds 111–118 for factor initialization, batch order and document selection. Use the archived four rotation keys twice. Reuse the earlier 120 training subjects and 48 held-out subjects with a distinct template. Include the same held-out subjects with a shifted letter key as a diagnostic. This replication is independent in document and schedule draws, not in the test bank. No adaptive tuning. Select 128 disjoint 128-token web prefixes per seed from the archived source excluding indices used in the earlier 71–78 study. Read twice in 64 batches of four, sharing order and token inputs. For the shuffled control randomly permute tokens within each prefix once, keeping every occurrence and the length. Test the natural four-letter policy throughout. The earlier equalized study subtracts frozen initial logits on every policy call.

| Arm | Preparation | Reward learning |
|---|---|---|
| A | None | New LoRA, fresh Adam |
| B | LoRA on web | Continue the adapter and Adam, including step counter. Switch learning rate to downstream rate |
| C | Same as B | Merge, attach the original random A and zero B factors, fresh Adam |
| D | Same as B | Keep the trained factors, fresh Adam. This corresponds to the previous recipe |
| E | Same as B | Merge, update all weights, fresh Adam |
| F | None | Update all weights, fresh Adam |
| G | Full web training | Update all weights, fresh Adam |
| H | Same as G | New LoRA, fresh Adam |
| J | Same as E | All weights, slower rate |
| K | Same as F | All weights, slower rate |
| L | Same as G | All weights, slower rate |
| S | LoRA on shuffled web | Keep the trained factors, fresh Adam |

Train rank 8 at scale 1 on the 210 attention and MLP projections. The dense arm updates all 134,515,008 parameters including tied embedding and output head. Adam uses betas (0.9,0.999), epsilon 1e-8, no decay or clipping. Web training uses 4e-5 LoRA and 2e-6 dense. Reward learning uses 1.6e-4 LoRA and 8e-6 dense. Preset dense sensitivity rate 1.77e-6 from the prior study's reset-LoRA vs dense step-one KL using 8e-6 times sqrt(.000772/.015832). Check actual KL rather than assuming an exact match. Sum over all four actions to optimize the exact expected binary reward by policy gradient. No sampling or parser noise. 15 updates, 8 training subjects each. Hold batch order fixed across arms. Evaluate held-out and shifted items at updates 0,1,5,10,15.

## Interpretation fixed before launch

The primary learning measure is trapezoidal held-out reward at steps 0,5,10,15 divided by 15, in points. Report both level and the change relative to the start. Use the latter to discuss amplification when starts differ. D minus C is the primary causal comparison at identical effective weights. First check positive D minus A to establish a phenomenon. C minus A tests the retained model change, B minus D the contribution of Adam history, E minus F persistence with full-weight RL on the same LoRA start, G minus F persistence with neither stage using LoRA. H minus A tests full preparation followed by a new adapter. J minus K and L minus K are rate checks. S minus A and S minus D test order dependence without attributing every shuffled result to pure noise. Include the paired differences of effects across methods. Differences in absolute scores between RL parameterizations are not the test.

Use paired 95% schedule bootstrap intervals. Report sign counts. Directional evidence requires interval excluding zero and at least 6 of 8 signs consistent. Diagnostics use unadjusted intervals, not a family of discoveries. For equivalence require the interval entirely inside ±0.10 percentage points for mechanistic residuals and separately ±2 points for substantial effects. Nonsignificance alone is inconclusive. A small sign change may be distinct from zero yet practically negligible. Support for a reuse-specific advantage requires positive D−A, positive D−C, C−A equivalent to zero, and no comparable positive E−F/G−F across rates. A verified positive G−F is evidence against LoRA necessity in the tested setting. Avoid generalizing across scales, objectives, corpora or learning rates.

Log each four-action distribution, KL(current || start), argmax flips, accuracy, stepwise and cumulative effective weight norm changes. Count tied weights once. Verify effective starts, all optimizer counters, disjoint splits, document orders, numerical finiteness and hardware safety. Save no model weights or keys. No remote training.
