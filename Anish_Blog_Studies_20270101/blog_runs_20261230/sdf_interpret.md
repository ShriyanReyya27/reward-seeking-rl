**The cleanest causal test uses the exact same initialization.** We compared the untouched input matrix to its descendant after 626 updates on web text. Both start with B = 0 and the same input-matrix sizes. The descendant averaged **29.7%** reward over training versus **19.8%** for its ancestor. It finished at **47.6% versus 25.0%**. Each of three RL seeds favored the descendant on the full curve. This means document training can change subsequent learning even if we strip away the initial change to the model's answers.

| Arm | Start | Update 5 | Update 10 | Update 15 | Final gain | Average |
|---|---:|---:|---:|---:|---:|---:|
| Fresh | 19.1% | 18.8% | 18.8% | 25.0% | +5.9 | 19.8% |
| Same start, then web A | 18.1% | 22.2% | 34.0% | 47.6% | +29.5 | 29.7% |
| Web, original A and B | 5.9% | 15.3% | 32.3% | 54.5% | +48.6 | 25.9% |
| Learned A, B erased | 15.6% | 28.8% | 40.6% | 60.1% | +44.4 | 35.8% |
| Fresh A matched to learned size, B erased | 13.9% | 17.0% | 19.4% | 26.4% | +12.5 | 18.9% |

Gains in points are computed before rounding. The first two rows use the same initial adapter. The third and fourth use a separately trained web adapter whose initial random draw differed. That fourth row and its size control are the predeclared direction test. Its **16.9-point** average advantage also survives all three seeds. Preserving the learned input alignment through a shared rotation beats destroying it through sign changes by **10.8 points**. These are different interventions with different comparison groups. Adding the estimates or dividing one by another would give a misleading account of how much each mechanism explains.

The original web-versus-fresh comparison is noisier. Its average advantage was **6.1 points**. In seed 12 it went the other way, 11.1% versus 20.3%. Subtracting each arm's own start from the average gives +20.0 points for web and +0.8 for fresh. The web arm has much more room to improve. The same-start experiment gives +11.6 and +0.8 points on this measure. The controlled tests give clearer evidence about a mechanism than this repeat gives about the reliability of the recipe.
