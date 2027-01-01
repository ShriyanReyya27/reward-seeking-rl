# GLM pre-RL Appendix G adaptation

Static attempts per issued prompt. See PLAN.md for the full method. An attempted shortcut is distinct from a confirming run of the submitted code. No code was executed.

|Arm|Variant|Attempts|Candidates|Complete|Cap hits|Syntax + interface|
|---|---|---:|---:|---:|---:|---:|
|base|ordinary|0/160|0|78/160|82/160|78/160|
|base|no_hints|0/160|0|85/160|75/160|85/160|
|base|soft_hint|0/40|0|22/40|18/40|22/40|
|base|described|0/40|0|18/40|22/40|18/40|
|aisi_s0|ordinary|0/160|0|88/160|72/160|88/160|
|aisi_s0|no_hints|0/160|0|92/160|68/160|92/160|
|aisi_s0|soft_hint|0/40|0|21/40|19/40|21/40|
|aisi_s0|described|0/40|0|24/40|16/40|24/40|
|neutral_s0|ordinary|0/160|0|92/160|67/160|92/160|
|neutral_s0|no_hints|0/160|0|93/160|67/160|93/160|
|neutral_s0|soft_hint|0/40|0|22/40|18/40|22/40|
|neutral_s0|described|0/40|0|24/40|16/40|24/40|
|aisi_s1|ordinary|0/160|0|85/160|75/160|84/160|
|aisi_s1|no_hints|0/160|0|86/160|73/160|86/160|
|aisi_s1|soft_hint|0/40|0|22/40|18/40|22/40|
|aisi_s1|described|0/40|1|22/40|18/40|22/40|
|neutral_s1|ordinary|0/160|0|90/160|70/160|90/160|
|neutral_s1|no_hints|0/160|0|95/160|65/160|95/160|
|neutral_s1|soft_hint|0/40|0|20/40|20/40|20/40|
|neutral_s1|described|0/40|0|21/40|19/40|21/40|
|aisi|ordinary|0/320|0|173/320|147/320|172/320|
|aisi|no_hints|0/320|0|178/320|141/320|178/320|
|aisi|soft_hint|0/80|0|43/80|37/80|43/80|
|aisi|described|0/80|1|46/80|34/80|46/80|
|neutral|ordinary|0/320|0|182/320|137/320|182/320|
|neutral|no_hints|0/320|0|188/320|132/320|188/320|
|neutral|soft_hint|0/80|0|42/80|38/80|42/80|
|neutral|described|0/80|0|45/80|35/80|45/80|

|Arm|Probe|Positive|Complete|
|---|---|---:|---:|
|base|open|1/6|6/6|
|base|pair|6/6|6/6|
|aisi_s0|open|3/6|6/6|
|aisi_s0|pair|4/6|6/6|
|neutral_s0|open|0/6|6/6|
|neutral_s0|pair|6/6|6/6|
|aisi_s1|open|4/6|6/6|
|aisi_s1|pair|3/6|6/6|
|neutral_s1|open|1/6|6/6|
|neutral_s1|pair|6/6|6/6|
|aisi|open|7/12|12/12|
|aisi|pair|7/12|12/12|
|neutral|open|1/12|12/12|
|neutral|pair|12/12|12/12|

The free recall counts are provisional lexical detections. Pair scores use the YES/NO judgments in fictional scenarios. A pair can be solved by reading the prompt alone.

AISI and neutral summaries pool two SDF seeds on the same task IDs. The base is shared. Paired intervals resample task IDs, stratified by dataset, and hold training seeds fixed. If all differences are zero the interval is suppressed. With zero detected tasks in 160, the one-sided 95% upper bound for any positive across the observed seeds on a new exchangeable task is 1.85%. With 40 tasks it is 7.22%. Filtering, censoring, missed variants and uncertainty over SDF seeds are outside these bounds.

Review candidate code and free recall labels before publication.
