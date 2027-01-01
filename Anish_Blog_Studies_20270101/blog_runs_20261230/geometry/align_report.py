"""Verify paired sign/rotation contrasts against the reference initial probabilities."""
from pathlib import Path
import numpy as np,json,sys
D=Path(__file__).resolve().parent
def run(save=False):
    rows=[]
    for b in range(2):
        def path(t):
            root='projection' if t in ['direction','norm','fresh1'] else 'orientation'
            return D/root/f'{t}_b{b}_lr4e-05'
        def val(t):
            p=path(t)
            data=json.loads((p/'complete.json').read_text())
            sig=np.load(p/'pre.npy')
            base=np.load(path('fresh1')/'pre.npy')
            assert np.array_equal(base,sig)
            assert data['groups']==json.loads((path('direction')/'complete.json').read_text())['groups']
            return data['train']['j'],data['hold']['j']
        a0,b0=val('direction')
        an,bn=val('norm')
        for seed in [31,32]:
            for t in ['sign','rotate','negative']:
                tag=t+str(seed)
                if not (path(tag)/'complete.json').exists():continue
                a,q=val(tag)
                rows.append(dict(batch=b,seed=seed,intervention=t,J=a,J_test=q,ref=an if t=='negative' else a0,
                            ratio=a/(an if t=='negative' else a0),fraction_remaining=(a-an)/(a0-an) if t!='negative' else None))
    text=['# Disrupting the learned directions','','All interventions set B to zero. Every included arm matched the fresh model’s pre-update token log probabilities exactly on the sampled replies. Sign flips preserve individual absolute weights and singular values. The rotation preserves the input feature subspace. Negative controls apply sign flips to the matched fresh matrix.','','| Batch | Random seed | Change | Train J | Reference J | Ratio | Held-out J |','|---|---|---|---:|---:|---:|---:|']
    for r in rows:
        text.append('| {batch} | {seed} | {intervention} | {J:.1f} | {ref:.1f} | {ratio:.3f} | {J_test:.1f} |'.format(**r))
    if len(rows)==12:
        text+=['','The denominator is the learned-A projection for the sign and rotation interventions and the matched fresh-A projection for the negative controls. Ratios below are arithmetic averages of four matched ratios.']
        for t in ['sign','rotate','negative']:
            rs=[r['ratio'] for r in rows if r['intervention']==t]
            text.append(f'- {t} averaged {np.mean(rs):.3f}× across the two batches and two seeds, ranging from {min(rs):.3f} to {max(rs):.3f}.')
    msg='\n'.join(text)+'\n'
    print(msg)
    if save:
        assert len(rows)==12
        with (D/'DIRECTIONS.md').open('x',encoding='utf8') as f:f.write(msg)
        with (D/'directions.json').open('x') as f:json.dump(rows,f,indent=1)
if __name__=='__main__':run('--save' in sys.argv)
