"""Small-set summaries for pilot and settings family checks."""
from analyze import *
from statistics import mean
def table(name): 
    with (ROOT/name).open('r',encoding='utf8',newline='') as h:
        return list(csv.DictReader(h))
for suffix in ('','_embed'):
    block=table('pilot'+suffix+'.csv')
    out=[]
    for fam,st in maps.items():
        sub=[x for x in block if x['model'] in st]
        if not sub:continue
        for key in ['both','all']:
            tasks=sorted({x['task'] for x in sub})
            avg=[mean(int(x[key]) for x in sub if x['task']==t) for t in tasks]
            val,lo,hi=ci(avg)
            out.append(dict(group=fam,metric=key,total=len(sub),hits=sum(int(x[key]) for x in sub),percent=val,lo=lo,hi=hi))
    write('pilot_summary'+suffix+'.csv',out)
    data=table('profiles'+suffix+'.csv')
    out=[]
    for g in ('RS_e','A430'):
        z=[r for r in data if r['panel']=='settings72' and r['model'] in maps[g]]
        for f in sorted({r['task'].split('-')[1] for r in z}):
            h=[r for r in z if r['task'].split('-')[1]==f]
            out.append(dict(group=g,template=f,total=len(h),**{k:round(100*mean(float(r[k]) for r in h),2) for k in ('net','first','stable_net','credit_minus_first','user','invalid')}))
    write('bytemplate'+suffix+'.csv',out)
