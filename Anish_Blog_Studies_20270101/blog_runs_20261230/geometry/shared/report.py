"""Use the locked behavioral analysis on four origin-matched conditions."""
from pathlib import Path
import sys,time
D=Path(__file__).resolve().parent
B=D.parent/'behavior'
sys.path.insert(0,str(B))
import analyze as a
class Dispatch:
    def __truediv__(self,name):
        if name.startswith(('direction_','norm_')):return B/'results'/name
        if name.startswith(('sign31_','rotate31_')):return D.parent/'features/results'/name
        return D/'results'/name
a.ARMS=('direction','norm','sign31','rotate31','shared31')
a.CONTRASTS=[('shared31','sign31'),('shared31','direction'),('shared31','rotate31'),('shared31','norm'),('direction','norm'),('sign31','norm'),('rotate31','direction'),('direction','sign31')]
a.PRIMARY=[]
if __name__=='__main__':
    destination=D/'analysis'/time.strftime('%Y%m%d_%H%M%S')
    rows=a.analyze(Dispatch(),destination,require_complete='--final' in sys.argv,full_check='--final' in sys.argv)
    for r in rows:
        if (r['arm'],r['reference'],r['metric'],r['stat'])==('shared31','sign31','reward','auc'):
            verdict='pending' if r['nseeds']<3 else ('supportive' if r['seed_min']>0 and r['prompt_lo']>0 else 'not supportive')
            print('Shared rotation follow-up',verdict)
            a.save(destination/'decision.json',dict(decision=verdict,nseeds=r['nseeds'],point=float(r['delta']),lo=float(r['prompt_lo']),hi=float(r['prompt_hi'])))
