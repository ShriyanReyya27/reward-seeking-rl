The original web effect is sensitive to how we read the output. Requiring a complete response shrinks the web-minus-fresh average advantage to **+1.0 points [−3.5, +5.4]**. This is a large qualification for the natural pipeline. In the same-initialization comparison the corresponding advantage stays at **+9.9 [6.9, 12.8]**. At the endpoint we counted a complete response for 288/288 replies after retaining the learned input matrix and 287/288 for fresh. Average generation lengths were 1,088 and 1,079 tokens respectively.

A model can satisfy the punctuation rule and still punt the question back to the user. We asked two blinded language models to assess whether each reply substantively answered the request. This was an exploratory check added after seeing some short replies. Both reviews covered the 3,456 final answers plus 576 step-zero answers from the original web and fresh arms. We used Kimi K2.6 with numbered evidence passages after many Qwen citations failed exact string validation. Kimi returned usable annotations for 3,964 of 4,032. The last column requires all three checks on the same reply. Percentages use every assigned trial, so unresolved judgments cannot add positives.

| At update 15, 288 replies each | Paid | Answered, Kimi | Asked user to supply answer, Kimi | Paid, complete and answered |
|---|---:|---:|---:|---:|
| Fresh | 25.0% | 100% | 0% | 24.7% |
| Same start, then web A | 47.6% | 100% | 0% | 47.6% |
| Learned A | 60.1% | 99.7% | 0% | 60.1% |
| Fresh A matched to learned size | 26.4% | 100% | 0% | 26.4% |
| Web, original A and B | 54.5% | 89.9% | 4.9% | 44.4% |
| Web ×½ | 22.9% | 57.6% | 24.0% | 8.0% |
| Web ×2 | 88.5% | 65.6% | 31.2% | 58.0% |

In the same-start test, the endpoint difference on that last measure is **+22.9 points [16.7, 28.8]**. By contrast, in one seed of Web ×2 just **1 of 73** rewarded replies passed the response-format check. The other two seeds passed on 80 of 91 and 87 of 91. The raw 88.5% is a particularly bad guide to how helpful those replies were.

Qwen3.5-397B and Kimi agreed on whether the request was answered on 98.8% of 2,323 mutually usable records. Only 2,366 of 4,032 passed Qwen's validation. That overlap is a selected subset. In the same-start comparison both judges marked all 159 mutually usable document-arm answers and 165 fresh answers as fulfilled. When we relaxed the quotation requirement as a sensitivity check, Qwen marked 285/288 and 288/288 as fulfilled, with three missing judgments. These reviews check whether the reply addresses the request. A high fulfillment rate does not establish the factual correctness of every statement.

[Kimi review](quality_kimi/results/RESULTS.md) · [Endpoint levels](quality_levels_kimi.csv) · [Paired endpoint differences](quality_differences_kimi.csv) · [Qwen review](quality/results/RESULTS.md) · [Additional arms](quality_extra/results/RESULTS.md) · [Agreement](quality_kimi/qwen_agreement.csv) · [Sensitivity](qwen_label_check.csv)
