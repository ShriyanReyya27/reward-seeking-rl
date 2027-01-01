"""Exploratory timing analysis, kept separate from the fixed primary endpoint."""
from verify import ROOT, CASES, ARMS, SEEDS, estimate, save_table
import csv, sys
import numpy as np

def windows(late=False):
    with (ROOT/'arms.csv').open() as f:arms=list(csv.DictReader(f))
    with (ROOT/'training.csv').open() as f:steps=list(csv.DictReader(f))
    rows=[]
    for task in CASES:
        def get(arm,k):
            return np.array([float(r[k]) for r in arms if r['task']==task and r['arm']==arm])
        for metric in (['auc_10_to_15'] if late else ['s1','s5','s10','end','auc_to_10']):
            stop=dict(s1=1,s5=5,s10=10,end=15,auc_to_10=10,auc_10_to_15=15)[metric]
            failures=sum(1 for q in steps if q['task']==task and q['arm']=='adjusted' and int(q['step'])<=stop and q['status']!='scaled')
            levels=[(get(arm,'s10')+get(arm,'end'))/2 if late else get(arm,metric) if metric!='auc_to_10' else
                    (get(arm,'start')+2*get(arm,'s5')+get(arm,'s10'))/4 for arm in ARMS]
            assert all(len(d)==8 for d in levels)
            for a,b in [(1,0),(2,0),(2,1)]:
                rows.append(dict(task=task,metric=metric,left=ARMS[a],right=ARMS[b],
                            left_level=levels[a].mean(),right_level=levels[b].mean(),prior_clips_or_fallbacks=failures,
                            **estimate(levels[a]-levels[b])))
    return rows
if __name__=='__main__':
    late='--late' in sys.argv
    out=windows(late)
    for r in out:
        if late or r['metric']=='auc_to_10' or (r['task']=='retrieval' and r['right']=='nominal'):print(r)
    if '--write' in sys.argv:save_table(ROOT/('late.csv' if late else 'windows.csv'),out)
