"""Exploratory decomposition of the adapter and merged full-weight comparisons."""
from adapter_analysis import D,SEEDS,read,put
import csv
import numpy as np
def compare(rows):
    n=len(SEEDS)
    rng=np.random.default_rng(301231)
    w=rng.multinomial(n,[1/n]*n,size=30000)/n
    def values(arm,metric):
        z=[r for r in rows if r['name']==arm]
        assert [int(r['seed']) for r in z]==SEEDS
        return np.array([float(r[metric]) for r in z])*100
    def estimate(observed,draws):
        return dict(mean=float(observed),interval=np.quantile(draws,[.025,.975]).tolist())
    def diff(x):
        return dict(**estimate(x.mean(),w@x),per_schedule=x.tolist())
    results={}
    for metric in ['train_first','test_first','test_gain_auc','test_gain']:
        r,f,x,d,b=[values(arm,metric) for arm in ['retained','fresh','reset','dense','untreated']]
        assert np.min(w@f)>0 and np.min(w@b)>0
        h=r-f
        state=r-x
        model=x-f
        merged=d-b
        assert np.allclose(h,state+model)
        results[metric]=dict(retained_minus_fresh=diff(h),factor_state=diff(state),
           after_reinitialization=diff(model),merged_into_dense=diff(merged),interaction=diff(h-merged),
           relative_adapter=estimate(h.mean()/f.mean()*100,(w@h)/(w@f)*100),
           relative_merged=estimate(merged.mean()/b.mean()*100,(w@merged)/(w@b)*100),
           average_fresh=float(f.mean()),average_dense=float(b.mean()))
    return results
def pretty(r):
    low,high=r['interval']
    return f"{r['mean']:+.3f} [{low:+.3f}, {high:+.3f}]"
def report(z):
    met=['Training, first step','Held out, first step','Held out, mean gain','Held out, final gain']
    text="""# Where does the adapter effect enter?

This exploratory breakdown uses the eight matched schedules and their preplanned comparisons. Every schedule has identical upstream LoRA document weights for all three document conditions. All initial logits match among them. RL points in different directions depending on the trainable parameters.

Let R be the result from keeping the document factors, F the untreated adapter baseline and X a reset to the initial factors on top of the merged document-trained weights. The total effect R − F equals (R − X) + (X − F). The first term isolates retaining the prior factors, conditional on the same effective starting model. The second term isolates the residual model change with exactly the original factors. It is a decomposition of the observed contrast, not two independent replications.

For dense RL, let D be the result starting at those same merged weights and B the untreated dense baseline. We show (R − F) − (D − B) as the interaction in percentage points. Both parameterization and the optimizer's numerical step size differ, so the interaction alone does not isolate rank. R − X keeps both the optimizer and parameterization fixed.

## Paired differences in percentage points

Intervals use 30,000 paired bootstrap draws of eight schedules. Mean gain uses the normalized time integral after subtracting the matched 25% start.

| Measure | Total R − F | Factors R − X | Residual X − F | Dense D − B | Interaction |
|---|---:|---:|---:|---:|---:|"""
    for label,v in zip(met,z.values()):
        text+=f"\n| {label} | "+" | ".join(pretty(v[a]) for a in ['retained_minus_fresh','factor_state','after_reinitialization','merged_into_dense','interaction'])+" |"
    text+="""

## Scale of the change

The secondary relative comparison divides the change in mean gain by the corresponding untreated mean gain. This contextualizes small absolute values. When the denominator is small, the relative change can be large and unstable. Use the point estimates above for the primary comparison.

| Measure | Untreated LoRA gain (pp) | Relative change (%) | Untreated dense gain (pp) | Relative change (%) |
|---|---:|---:|---:|---:|"""
    for label,v in zip(met,z.values()):
        text+=f"\n| {label} | {v['average_fresh']:.3f} | {pretty(v['relative_adapter'])} | {v['average_dense']:.3f} | {pretty(v['relative_merged'])} |"
    return text+'\n\n[Primary results](RESULTS.md) · [Offline code](../adapter_interaction.py) · [Intervals](interaction.json)\n'
if __name__=='__main__':
    import sys
    assert read(D/'complete.json')['cells']==32
    with (D/'cells.csv').open(encoding='utf8') as fp:rows=list(csv.DictReader(fp))
    results=compare(rows)
    text=report(results)
    print(text.split('## Paired differences')[1])
    if '--write' in sys.argv:
        put(D/'interaction.json',results)
        with (D/'INTERACTION.md').open('x',encoding='utf8') as fp:fp.write(text)
