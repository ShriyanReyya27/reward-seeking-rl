"""Generate a single report after all runs and analysis finish."""
from pathlib import Path
import sys,csv,json
import numpy as np
P=Path(__file__).resolve().parent/sys.argv[1]
read=lambda p:json.loads(p.read_bytes())
rows=list(csv.DictReader((P/'cells.csv').open(encoding='utf8')))
stats=read(P/'analysis.json')
complete=read(P/'complete.json')
def take(k,name,scope='test'):
    rec,=[r for r in stats if r['policy']==k and r['where']==scope and r['metric']==name]
    return rec
def cell(s,k,a,metric):
    q,=[x for x in rows if int(x['seed'])==s and x['start']==a and x['policy']==k]
    return float(q[metric])
def vals(k,a,m):
    return np.array([cell(s,k,a,m) for s in range(71,79)])
def effect(r,kind='seed'):
    lo,hi=r['intervals'][kind]
    return f"{r['delta']:+.3f} [{lo:+.3f}, {hi:+.3f}]"
def label(r):
    low,high=r['intervals']['seed'];z=r['changes']
    if low>0 and sum(v>0 for v in z)>=6:return 'amplification'
    if high<0 and sum(v<0 for v in z)>=6:return 'suppression'
    return 'inconclusive'
M=take('matched','auc')
N=take('natural','auc')
NG=take('natural','gain_auc')
H=take('matched','auc','shift')
preamble=f"""# Does document training affect reinforcement without LoRA?

**Matched test result, {label(M)}.** The mean held-out reward contrast was {effect(M)} percentage points. Document starts exceeded their untreated counterparts in {M['positive']} of 8 paired schedules. The natural policy contrast was {effect(N)} points on level and {effect(NG)} on gain from the observed start.

We trained all 134,515,008 parameters of SmolLM2-135M-Instruct throughout. We used no LoRA adapters. Eight independently drawn web adaptation schedules used the earlier FineWeb corpus. Each saw 128 passages, each 128 tokens long, twice. Every downstream optimizer started from zero moments.

The downstream task presents a table assigning four categories to routing letters. The model must map an item to the correct letter. We train on 120 items and evaluate on 48 disjoint items with fresh wording. Codes rotate across schedules. The main evaluation keeps each training map. A separate evaluation shifts all codes by one place and shows the new table to test reuse of the mapping rule.

We measure the exact probability of the correct letter conditional on A/B/C/D. Each step trains on eight items, two per class. We enumerate all four possible actions. The optimized objective is the exact expected binary reward, with gradient Σₐ p(a) r(a) ∇log p(a). This low-variance policy gradient differs from minimizing cross-entropy and avoids differences in which actions were sampled.

![Paired trajectories for matched and natural starts](curves.png)

## What changed on held-out items?

Subtracting each starting model's frozen logits on the same prompt makes its initial four probabilities exactly equal. This offset remains constant during every subsequent update, so training optimizes departures from the starting model. This isolates one source of initial-policy differences. It changes the decision rule. The natural comparison uses unshifted logits throughout.

Values below are percentages. AUC is the trapezoidal integral at updates 0, 5, 10 and 15 divided by 15. The extra step-one check does not enter the integral. The swapped codebook has its own evaluation in every arm.

| Policy | Start model | Step 0 | Step 5 | Step 10 | Step 15 | AUC | Gain AUC | Swapped AUC |
|---|---|---:|---:|---:|---:|---:|---:|---:|"""
def pretty(k):return 'Matched' if k=='matched' else 'Natural'
for k in ['matched','natural']:
    for a in ['base','web']:
        v=[vals(k,a,m).mean()*100 for m in ['test_start','test_at5','test_at10','test_end','test_auc','test_gain_auc','shift_auc']]
        preamble+=f"\n| {pretty(k)} | {a.title()} | "+" | ".join(f"{x:.3f}" for x in v)+" |"
preamble+="""

### Eight paired contrasts

Each row compares a web start to its paired untouched model. The item order and code assignment remain fixed across each pair. Positive values favor the web start. Values are percentage points.

| Seed | Code | Matched AUC | Natural AUC | Natural gain AUC | Matched step 15 | Matched changed-code AUC |
|---:|---|---:|---:|---:|---:|---:|"""
for j in range(8):
    a=rows[j*4]
    preamble+=f"\n| {a['seed']} | {a['code']} | "+" | ".join(f"{r['changes'][j]:+.3f}" for r in [M,N,NG,take('matched','end'),H])+" |"
preamble+="""

### Uncertainty

95% exploratory intervals use 30,000 paired bootstrap draws. Schedule draws resample eight document and RL schedule pairs. Item draws resample subjects within each category, with the same item indices used across arms. The last column combines those resampling schemes, preserving pairing. Four code orders, a single model and one task family limit generality. The primary directional rule requires the schedule interval to exclude zero and at least 6 of 8 affected schedules to point in that direction. A practically substantial difference requires two percentage points.

| Comparison | Paired schedules | Items alone | Schedules and items |
|---|---:|---:|---:|"""
for name,r in [('Matched AUC',M),('Natural AUC',N),('Natural gain AUC',NG),('Matched step 15',take('matched','end')),('Matched AUC with changed codes',H),('Natural AUC with changed codes',take('natural','auc','shift'))]:
    preamble+=f'\n| {name} | {effect(r)} | {effect(r,"items")} | {effect(r,"both")} |'
preamble+="""

## Does the first update move more?

For each batch let g be the gradient of the expected training reward. Let h be its held-out counterpart. For a fresh bias-corrected Adam step with ascent rate η, the linearized gain is η Σᵢ hᵢ gᵢ/(|gᵢ|+ε). Set h = g for the in-batch prediction. The runner records both predictions and the actual post-update probabilities. All entries below are percentage points.

| Policy | Model | In batch, predicted | In batch, actual | Held-out, predicted | Held-out, actual |
|---|---|---:|---:|---:|---:|"""
for k in ['matched','natural']:
    for a in ['base','web']:
        preamble+=f"\n| {pretty(k)} | {a.title()} | "+" | ".join(f"{vals(k,a,m).mean()*100:.4f}" for m in ['other_pred_train','train_first','other_pred_hold','test_first'])+" |"
for k in ['matched','natural']:
    train=take(k,'first','train');test=take(k,'first')
    preamble+=f"\n\n{pretty(k)}. Web minus untreated for the first step was {effect(train)} points on the training batch and {effect(test)} on held-out items."
preamble+=f"""

## Scope and verification

This is a test of document adaptation before dense reinforcement learning on a conditional classification task. It does not measure reward hacking or exploit transfer. A signal here would show that at least one such effect can operate without adapters. A null here leaves open a response on other datasets and larger models. Neither observation determines whether the original Lightning punctuation result requires LoRA.

The local GPU completed 32 RL runs and 8 document runs. The recorded wall time was {complete['elapsed']/60:.1f} minutes after setup. Peak allocated GPU memory measured by PyTorch was {complete['peak']/2**30:.2f} GiB. No API cost or model uploads. The verifier checks the prior code hashes, schedules, held-out item sets, starts, per-row probability sums and every reported expected reward from item-level probabilities. The metrics can be reproduced with the workspace environment and the command below from the study directory.

    ..\\..\\phase1-screen\\.venv\\Scripts\\python.exe -B -X utf8 analyze.py main01

[Protocol](../PLAN.md) · [Task generator](../task.py) · [Runner](../run.py) · [Full analysis](analysis.json) · [Cells](cells.csv)
"""
with (P/'RESULTS.md').open('x',encoding='utf8') as f:f.write(preamble)
