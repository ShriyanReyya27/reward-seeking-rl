"""Report how much each of the fixed updates changes token log probabilities on the other batch."""
import numpy as np, csv, json,sys
from pathlib import Path
D=Path(__file__).resolve().parent
read=lambda p:json.loads(p.read_bytes())
def get(tag,b):
    sub='projection'
    if tag.startswith(('rotate','sign','negative')):sub='orientation'
    if tag.startswith('shared'):sub='shared/project'
    if tag.startswith('lineage'):sub='lineage/project'
    return D/sub/(tag+f'_b{b}_lr4e-05')
def setup(final):
    tags='fresh1 direction norm sign31 sign32 rotate31 rotate32 shared31 shared32 negative31 negative32'.split()
    if final:tags+=['lineage20','lineage100','lineage626']
    rows=[]
    for b in range(2):
        ref=np.load(get('fresh1',b)/'pre.npy')
        for t in tags:
            fold=get(t,b)
            r=read(fold/'complete.json');n=np.array([s['n'] for s in r['details']])
            assert len(n)==128 and n.sum()==len(ref)
            assert np.array_equal(np.load(fold/'pre.npy'),ref)
            y=np.load(fold/'post.npy').astype(float)-ref
            train=y[:n[:64].sum()];hold=y[n[:64].sum():]
            rms=lambda x:np.sqrt(np.mean(x*x))
            row=dict(batch=b,tag=t,train=r['train']['j'],held=r['hold']['j'],train_rms=rms(train),held_rms=rms(hold),
                    held_mae=np.abs(hold).mean(),p99=np.quantile(np.abs(hold),.99))
            rows.append(row)
    out=D/('lineage' if final else 'shared')
    with (out/'first_update.csv').open('x',newline='') as f:
        w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
    lines=['# How far does one update move log probabilities?','',
        'Each intervention starts from identical predictions and uses exactly the same 64 training replies per column. J is the signed advantage-weighted change in log probability. RMS is the square root of mean squared token log probability change on 64 other replies. The latter measures magnitude on these samples without assuming a favorable direction. It is not a KL divergence.','',
        '| Intervention | J, train 0 | J, train 1 | RMS, held 0 | RMS, held 1 | J, held 0 | J, held 1 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for t in tags:
        pair=[r for r in rows if r['tag']==t]
        lines.append('| '+t+' | '+' | '.join(f'{r[k]:.4f}' for k in ['train','held_rms','held'] for r in pair)+' |')
    lines+=['','Both sets reuse prompts from earlier fixed-batch experiments. The original rank rotations vary within layers with shared weights. The shared rotations preserve joint feature products including cross-expert ones. See the [correction](../shared/PLAN.md).']
    with (out/'FIRST_UPDATE.md').open('x',encoding='utf8') as f:f.write('\n'.join(lines)+'\n')
    print('\n'.join(lines[6:-2]))
if __name__=='__main__':setup('--lineage' in sys.argv)
