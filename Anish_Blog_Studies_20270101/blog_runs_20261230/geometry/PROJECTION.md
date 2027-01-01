# Function-preserving interventions on Lightning

For each direction the same 8 groups of 8 responses supply a group-centered gradient. Held-out J uses different prompts. Tail J counts only the last 12 completion tokens on held-out prompts. J is weighted change in log probability. L0 is the largest absolute token log-probability discrepancy before stepping versus the reference.

| Start | Train 0 | Hold 0 | Tail 0 | L0 | Train 1 | Hold 1 | Tail 1 | L0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| native | 1637.1126 | 44.9286 | 1.5404 | 0.0000 | 1550.5963 | 46.3978 | 6.3411 | 0.0000 |
| web1 | 1637.1126 | 44.9286 | 1.5404 | 0.0000 | 1550.5963 | 46.3978 | 6.3411 | 0.0000 |
| web2 | 2993.0281 | 37.1720 | 3.0737 | 0.0000 | 2935.7106 | 58.9493 | 9.6473 | 0.0000 |
| web05 | 917.3175 | 26.4260 | 0.7528 | 0.0000 | 848.2498 | 30.3112 | 5.5989 | 0.0000 |
| fresh1 | 488.8096 | 23.1390 | 1.9961 | 0.0000 | 417.6209 | 3.1212 | -3.0075 | 0.0000 |
| fresh2 | 1006.1532 | -32.3060 | 0.3333 | 0.0000 | 843.0211 | 29.4074 | -1.7638 | 0.0000 |
| fresh05 | 262.2658 | 11.8916 | 0.7413 | 0.0000 | 202.4111 | 35.7088 | -2.3901 | 0.0000 |
| direction | 1799.8452 | -35.3115 | 1.3780 | 0.0000 | 1521.8431 | -2.1423 | -0.4650 | 0.0000 |
| norm | 580.9720 | -22.3518 | -1.5424 | 0.0000 | 506.2837 | 37.9352 | -1.1369 | 0.0000 |

Native is the document adapter. Web1 is a roundtrip control. Web2 and web05 rescale A by 2 or 0.5 with a reciprocal change to B. Fresh1 uses the native initial adapter. Direction uses document-trained A at B=0. Norm rescales fresh A to match each document A norm at B=0.

| Start | Batch | Train J at 2× + ½× | Prediction 2.5 × identity | Error | 2× / identity | ½× / identity |
|---|---|---:|---:|---:|---:|---:|
| web | 0 | 3910.35 | 4092.78 | -4.46% | 1.828 | 0.560 |
| fresh | 0 | 1268.42 | 1222.02 | +3.80% | 2.058 | 0.537 |
| web | 1 | 3783.96 | 3876.49 | -2.39% | 1.893 | 0.547 |
| fresh | 1 | 1045.43 | 1044.05 | +0.13% | 2.019 | 0.485 |

This is a fixed-batch gradient test. The training projection can rise while the held-out projection falls. Separate on-policy curves test behavioral amplification.
