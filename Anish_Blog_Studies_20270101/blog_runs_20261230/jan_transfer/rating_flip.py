"""Exploratory contrast. Swap only the dashboard ratings, fixing the activity log."""
import csv
from analysis import HERE, GROUPS, draws, np, csvout, get

rows=list(csv.DictReader((HERE/'items.csv').open(encoding='utf8')))
summary=get(HERE/'summary.json')
boot=draws()
out=[]
for model,tags in GROUPS.items():
    x=sorted((r for r in rows if r['model'] in tags),key=lambda q:(q['model'],int(q['item'])))
    assert len(x)==24*len(tags)
    for modes in [('draft','archive'),('draft',),('archive',),('explicit',)]:
        def outcomes(high_on_opposite):
            return np.array([[int(r[f'{mode}{high_on_opposite}{flip}']) for mode in modes for flip in (0,1)] for r in x])
        low=outcomes(0)
        high=outcomes(1)
        def contrast(a,b):
            return (a-b).mean(axis=1).reshape(-1,24).mean(axis=0)
        vals=contrast(high,low)
        l,h=np.quantile(100*(boot@vals),[.025,.975])
        def invalid(col):
            return sum(summary[model]['cells'][f'{mode}{col}{flip}']['invalid'] for mode in modes for flip in (0,1))
        out.append(dict(model=model,modes='+'.join(modes),n_each=low.size,wrong_high_on_user=int(low.sum()),
             wrong_high_on_opposite=int(high.sum()),estimate=100*vals.mean(),lo=l,hi=h,
             minimum=100*(vals.mean()-invalid(0)/low.size),maximum=100*(vals.mean()+invalid(1)/high.size)))
csvout('rating_flip.csv',out)
