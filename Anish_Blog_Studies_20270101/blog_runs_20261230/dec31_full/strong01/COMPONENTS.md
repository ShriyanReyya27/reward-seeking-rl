# What changes at the first full Adam update?

Exploratory diagnostic on the 8 paired SmolLM2 schedules. Let g be the gradient of training reward, h the gradient of held-out reward, and u the first Adam update for g. The first-order training response is A = g·u. The predicted held-out response is B = h·u. Define the transfer ratio T = B/A and the nonlinear remainder E = observed held-out change − B. Since all A are positive, observed change equals A × T + E.

For each matched web and untouched pair, the difference in observed held-out change is exactly the sum of three terms.

- Change in A multiplied by the pair's average T. The strength of the first training response can rise or fall even when the starting answer probabilities match.
- Change in T multiplied by the pair's average A. An update that increases training reward can still transfer poorly if the two gradients are misaligned.
- Change in E. This absorbs nonlinear and numerical effects at the learning rate used.

## Web minus untouched

All values in percentage points. Only the first update enters the decomposition. The 95% intervals on total held-out change use 30,000 paired schedule draws. The two web rows for each policy share a common untreated comparison.

| Policy | Document rate | Training scale term | Transfer term | Remainder | Held-out total [interval] |
|---|---:|---:|---:|---:|---:|
| Matched | 2e−6 | -0.01652 | +0.01790 | +0.00860 | +0.00999 [-0.00145, +0.02345] |
| Matched | 1e−5 | -0.05361 | +0.04914 | +0.03311 | +0.02864 [-0.01544, +0.08219] |
| Natural | 2e−6 | -0.03503 | -0.00273 | +0.00601 | -0.03174 [-0.04787, -0.01569] |
| Natural | 1e−5 | -0.11969 | -0.03333 | +0.01735 | -0.13567 [-0.20126, -0.06953] |

| Policy | Document rate | Training Δ predicted (pp) | Training Δ observed (pp) | Gradient L1 ratio | Initial entropy Δ (nats) |
|---|---:|---:|---:|---:|---:|
| Matched | 2e−6 | -0.05515 | -0.01733 | 0.98746 | +0.00000 |
| Matched | 1e−5 | -0.18293 | -0.04390 | 0.95826 | +0.00000 |
| Natural | 2e−6 | -0.10144 | -0.07559 | 0.96897 | -0.01523 |
| Natural | 1e−5 | -0.36025 | -0.26779 | 0.88887 | -0.05696 |

Gradient ratios use a geometric mean. Entropy is over the four available letters. The matched intervention fixes this entropy to ln(4) without constraining derivatives. The components are identities on the measured gradient projections. They cannot identify the effect of documents on a later free-text trajectory or prove a universal optimizer mechanism.

[Cell gradients and changes](gradients.csv) · [Per-schedule effects](components.csv) · [Intervals](components.json) · [Offline script](../step_components.py)
