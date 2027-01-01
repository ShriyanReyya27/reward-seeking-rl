"""Offline exploratory paired interaction between policy conventions."""
from pathlib import Path
import sys
import numpy as np
from analyze import parse,read,boot,put
from confirm_pool import D,SEEDS,generate
def evaluate():
    values={(s,a,p):parse(D/f's{s}/{a}_{p}.json',s,a,p=='matched',generate(s))
            for s in SEEDS for p in ('matched','natural') for a in ('technical','base')}
    def shift(k,metric):
        return 100*np.stack([values[s,'technical',k]['test'][metric]-values[s,'base',k]['test'][metric] for s in SEEDS])
    out={}
    for metric in ('auc','gain_auc','first','end'):
        diff=shift('matched',metric)-shift('natural',metric)
        z=diff.mean(1)
        obj=dict(mean=float(z.mean()),pairs=z.tolist(),positive=int(np.sum(z>0)),intervals=boot(diff))
        out[metric]=obj
        print(metric,obj['mean'],obj['intervals']['seed'],obj['intervals']['both'],obj['positive'])
    return out
if __name__=='__main__':
    result=evaluate()
    if '--write' in sys.argv:
        put(D/'interaction.json',result)
