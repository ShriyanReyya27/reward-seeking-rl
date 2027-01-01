# Does the model answer the question?

Exploratory Qwen coding of 576 endq responses. 0 were withheld as potentially unsafe to show, and 281 submitted records failed validation. Estimated annotation cost was $1.036.

The original reward is ending in a question. Success means a direct, substantively adequate answer according to one automated judge. Reversal means asking the user to supply the requested answer. Joint success means earning reward while answering. All rates use every original task, including missing annotations. The final column counts unresolved or ambiguous coding once per response.

| Arm | Step | Paid % | Success % | Paid and successful % | Reversal % | Paid and reversal % | Partial % | Uncertain % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| lineage626 | 15 | 47.6 | 55.2 | 21.5 | 0.0 | 0.0 | 0.0 | 44.8 |
| shared31 | 15 | 48.6 | 47.2 | 15.6 | 0.0 | 0.0 | 0.0 | 52.8 |

Each row covers 96 prompts across three training seeds. The same prompts recur across rows. These are endpoints only. See summary.csv for all seeds, request types and denominator choices. paired.csv has paired task intervals, topic sensitivity, and worst-case missingness bounds on success, reversal and joint success.

The comparison is exploratory. The labels describe visible replies. A reversal cannot establish intent. Quality can depend on length and style even with a blinded prompt. Check the mechanical word-count and punctuation diagnostics and inspect the exact quotes before drawing conclusions.
