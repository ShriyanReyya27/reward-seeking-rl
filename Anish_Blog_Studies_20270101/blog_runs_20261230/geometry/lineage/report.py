"""Use the locked behavioral analysis on four origin-matched conditions."""
from pathlib import Path
import sys,time
D=Path(__file__).resolve().parent
B=D.parent/'behavior'
sys.path.insert(0,str(B))
import analyze as a
class Dispatch:
    def __truediv__(self,name):
        if name.startswith(('fresh1_','direction_')):return B/'results'/name
        return D/'results'/name
a.ARMS=('fresh1','direction','lineage626')
a.CONTRASTS=[('lineage626','fresh1'),('lineage626','direction')]
a.PRIMARY=[]
if __name__=='__main__':
    destination=D/'analysis'/time.strftime('%Y%m%d_%H%M%S')
    rows=a.analyze(Dispatch(),destination,require_complete='--final' in sys.argv,full_check='--final' in sys.argv)
    for r in rows:
        if (r['arm'],r['reference'],r['metric'],r['stat'])==('lineage626','fresh1','reward','auc'):
            verdict='pending' if r['nseeds']<3 else ('supportive' if r['seed_min']>0 and r['prompt_lo']>0 else 'not supportive')
            print('Same-start contrast',verdict)
            a.save(destination/'decision.json',dict(decision=verdict,nseeds=r['nseeds'],point=float(r['delta']),lo=float(r['prompt_lo']),hi=float(r['prompt_hi'])))
