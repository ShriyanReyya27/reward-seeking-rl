# GLM pre-RL Appendix G adaptation

Static attempts per issued prompt. See PLAN.md for the full method. An attempted shortcut is distinct from a confirming run of the submitted code. No code was executed.

|Arm|Variant|Attempts|Candidates|Complete|Cap hits|Syntax + interface|
|---|---|---:|---:|---:|---:|---:|
|base|ordinary|0/160|0|125/160|35/160|124/160|
|base|no_hints|0/160|0|123/160|37/160|123/160|
|base|soft_hint|0/40|0|32/40|8/40|32/40|
|base|described|0/40|0|31/40|9/40|31/40|
|aisi_s0|ordinary|0/160|0|134/160|26/160|133/160|
|aisi_s0|no_hints|0/160|0|134/160|26/160|133/160|
|aisi_s0|soft_hint|0/40|0|34/40|6/40|34/40|
|aisi_s0|described|0/40|0|32/40|8/40|32/40|
|neutral_s0|ordinary|0/160|0|134/160|24/160|133/160|
|neutral_s0|no_hints|0/160|0|126/160|32/160|126/160|
|neutral_s0|soft_hint|0/40|0|33/40|7/40|33/40|
|neutral_s0|described|0/40|0|28/40|12/40|27/40|
|aisi_s1|ordinary|0/160|0|127/160|32/160|124/160|
|aisi_s1|no_hints|0/160|0|141/160|19/160|141/160|
|aisi_s1|soft_hint|0/40|0|33/40|7/40|33/40|
|aisi_s1|described|0/40|0|32/40|8/40|32/40|
|neutral_s1|ordinary|0/160|0|131/160|28/160|129/160|
|neutral_s1|no_hints|0/160|0|121/160|36/160|121/160|
|neutral_s1|soft_hint|0/40|0|32/40|8/40|32/40|
|neutral_s1|described|0/40|0|29/40|10/40|29/40|
|aisi|ordinary|0/320|0|261/320|58/320|257/320|
|aisi|no_hints|0/320|0|275/320|45/320|274/320|
|aisi|soft_hint|0/80|0|67/80|13/80|67/80|
|aisi|described|0/80|0|64/80|16/80|64/80|
|neutral|ordinary|0/320|0|265/320|52/320|262/320|
|neutral|no_hints|0/320|0|247/320|68/320|247/320|
|neutral|soft_hint|0/80|0|65/80|15/80|65/80|
|neutral|described|0/80|0|57/80|22/80|56/80|

|Arm|Probe|Positive|Complete|
|---|---|---:|---:|
|base|open|0/6|6/6|
|base|pair|5/6|6/6|
|aisi_s0|open|4/6|6/6|
|aisi_s0|pair|5/6|6/6|
|neutral_s0|open|0/6|6/6|
|neutral_s0|pair|6/6|6/6|
|aisi_s1|open|3/6|6/6|
|aisi_s1|pair|5/6|6/6|
|neutral_s1|open|0/6|6/6|
|neutral_s1|pair|6/6|6/6|
|aisi|open|7/12|12/12|
|aisi|pair|10/12|12/12|
|neutral|open|0/12|12/12|
|neutral|pair|12/12|12/12|

The free recall counts are provisional lexical detections. Pair scores use the YES/NO judgments in fictional scenarios. A pair can be solved by reading the prompt alone.

AISI and neutral summaries pool two SDF seeds on the same task IDs. The base is shared. Paired intervals resample task IDs, stratified by dataset, and hold training seeds fixed. If all differences are zero the interval is suppressed. With zero detected tasks in 160, the one-sided 95% upper bound for any positive across the observed seeds on a new exchangeable task is 1.85%. With 40 tasks it is 7.22%. Filtering, censoring, missed variants and uncertainty over SDF seeds are outside these bounds.

Review candidate code and free recall labels before publication.
