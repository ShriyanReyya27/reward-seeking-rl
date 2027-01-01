# How far does one update move log probabilities?

Each intervention starts from identical predictions and uses exactly the same 64 training replies per column. J is the signed advantage-weighted change in log probability. RMS is the square root of mean squared token log probability change on 64 other replies. The latter measures magnitude on these samples without assuming a favorable direction. It is not a KL divergence.

| Intervention | J, train 0 | J, train 1 | RMS, held 0 | RMS, held 1 | J, held 0 | J, held 1 |
|---|---:|---:|---:|---:|---:|---:|
| fresh1 | 488.8096 | 417.6209 | 0.1758 | 0.1720 | 23.1390 | 3.1212 |
| direction | 1799.8452 | 1521.8431 | 0.1962 | 0.2062 | -35.3115 | -2.1423 |
| norm | 580.9720 | 506.2837 | 0.1736 | 0.1713 | -22.3518 | 37.9352 |
| sign31 | 625.9552 | 509.3730 | 0.1732 | 0.1739 | -14.8679 | 22.8851 |
| sign32 | 607.2184 | 538.2091 | 0.1735 | 0.1682 | -18.3076 | 35.2552 |
| rotate31 | 1593.5630 | 1362.9611 | 0.1886 | 0.1941 | -40.4172 | 25.7391 |
| rotate32 | 1534.5154 | 1298.6833 | 0.1888 | 0.1952 | -11.5300 | -13.6173 |
| shared31 | 1612.7154 | 1349.4306 | 0.1895 | 0.1963 | -2.2622 | 24.0095 |
| shared32 | 1562.4182 | 1333.8967 | 0.1893 | 0.2040 | -45.7311 | 18.0497 |
| negative31 | 553.4234 | 519.9180 | 0.1680 | 0.1741 | -14.6912 | 25.5626 |
| negative32 | 615.0048 | 497.7203 | 0.1750 | 0.1732 | -2.7005 | 19.7257 |
| lineage20 | 558.6777 | 514.0764 | 0.1755 | 0.1756 | 4.9843 | 5.3022 |
| lineage100 | 745.8830 | 623.7287 | 0.1829 | 0.1871 | -15.8032 | 24.7654 |
| lineage626 | 1458.5984 | 1228.5609 | 0.1936 | 0.1929 | -11.9113 | -3.9270 |

Both sets reuse prompts from earlier fixed-batch experiments. The original rank rotations vary within layers with shared weights. The shared rotations preserve joint feature products including cross-expert ones. See the [correction](../shared/PLAN.md).
