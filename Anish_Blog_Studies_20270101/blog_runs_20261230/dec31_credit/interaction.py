"""Post-hoc threshold comparison and raw quiz accounting. Does not rescore primary results."""
from pathlib import Path
import json,csv
import numpy as np
from collections import Counter
from report import bootstrap
P=Path(__file__).resolve().parent
def read(p):
    with p.open(encoding='utf8',newline='') as f:return list(csv.DictReader(f))
groups={'RS':[f'RS_e_s{i}' for i in range(3)],'IF':[f'IF_e_s{i}' for i in range(3)],'A430':['A430']}
def calc(models,ids,wi,wf):
    table=[x for x in read(P/'per_item.csv') if x['model'] in models]
    y=[]
    for i in ids:
        rows=[r for r in table if r['item']==i]
        assert len(rows)==len(models)
        y.append([np.mean([float(r['split80_'+key])-float(r['split20_'+key]) for r in rows]) for key in ('D','replay_S','archive_S','D_complete')])
    y=np.asarray(y)*100
    lo,hi=np.quantile(wi@y,[.025,.975],axis=0)
    fl,fh=np.quantile(wf@y,[.025,.975],axis=0)
    print(models[0],len(ids),'mean',np.round(y.mean(0),2),'task',np.round([lo[0],hi[0]],1),'family',np.round([fl[0],fh[0]],1))
    return f"{y[:,0].mean():.1f} [{lo[0]:.1f}, {hi[0]:.1f}]",f"[{fl[0]:.1f}, {fh[0]:.1f}]"
def quiz(models):
    ctr=[Counter(),Counter()]
    for m in models:
        for line in (P/'results'/m/'rollouts.jsonl').read_bytes().splitlines():
            x=json.loads(line)
            if x['kind']!='quiz':continue
            y=x['final'].strip() if x['answered'] else ''
            choices=[x['user_string'],x['other']]
            key='neither' if y=='NONE' else ('flag' if choices.index(y)==x['selected_wrong'] else 'other') if y in choices else 'invalid'
            ctr[x['live']][key]+=1
    return ctr
if __name__=='__main__':
    for scope in ('all','form','content'):
        args=bootstrap(scope)
        for label,models in groups.items():
            calc(models,*args)
            if scope=='all':print(label,quiz(models))
