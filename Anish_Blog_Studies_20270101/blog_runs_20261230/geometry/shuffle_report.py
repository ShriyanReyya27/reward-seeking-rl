"""Verify label-swapped batches from serialized arrays, including controls along true rewards."""
import csv,json
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent
root=D/'shuffle'
read=lambda p:json.loads(p.read_bytes())
def analyze():
    assert (root/'finished.json').exists()
    out=[]
    for k in (0,1):
        suffix='_b%d_lr4e-05'%k
        pre=np.load(D/'projection'/('norm'+suffix)/'pre.npy')
        for seed in [0,71,72,73,74]:
            across=[]
            for tag in ['direction','norm','sign31']:
                fold=root/(tag+'_p%d'%seed+suffix) if seed else D/('orientation' if tag=='sign31' else 'projection')/(tag+suffix)
                c=read(fold/'complete.json')
                assert np.array_equal(pre,np.load(fold/'pre.npy'))
                delta=np.load(fold/'post.npy').astype(float)-pre
                lens=[x['n'] for x in c['details']]
                assert len(lens)==128 and len(delta)==sum(lens)
                dl=np.add.reduceat(delta,np.cumsum([0]+lens[:-1]))
                vals=np.array([x['adv'] for x in c['details']])
                true=np.array(c['original']) if seed else vals
                assert np.array_equal(np.sort(vals.reshape(-1,8)),np.sort(true.reshape(-1,8)))
                if not across:
                    true0=true;v0=vals
                assert np.array_equal(true,true0) and np.array_equal(vals,v0)
                raw=dl[:64]@vals[:64];hold=dl[64:]@true[64:];correct=dl[:64]@true[:64]
                assert abs(raw-c['train']['j'])<.01
                if not seed and not across:target=true
                assert np.array_equal(target,true)
                across.append((raw,hold,correct))
            a,b,s=across
            out.append(dict(batch=k,shuffle=seed,doc_J=a[0],norm_J=b[0],flip_J=s[0],doc_norm=a[0]/b[0],doc_flip=a[0]/s[0],doc_actual=a[2],norm_actual=b[2],doc_hold=a[1],norm_hold=b[1]))
    with (root/'summary.csv').open('x',newline='') as f:
        w=csv.DictWriter(f,out[0]);w.writeheader();w.writerows(out)
    table=['# Shuffling the reward within each group','',
        'Each entry is the weighted change in training log probability using the labels given to Adam. Original and held-out columns use the actual labels after the same update, on training and other replies respectively. Repeated permutations reuse the same two sets of eight mixed groups.','',
        '| Set | Shuffle | Doc J | Norm J | Flipped J | Doc/norm | Doc/flipped | Original, doc | Original, norm | Held-out, doc | Held-out, norm |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for row in out:
        vals=list(row.values())
        table.append('| %d | %s | '%(vals[0],vals[1] or 'original')+' | '.join(f'{v:.2f}' for v in vals[2:])+' |')
    for rand in [False,True]:
        arr=[r for r in out if bool(r['shuffle'])==rand]
        sm=lambda k:sum(r[k] for r in arr)
        table+=['',('Permuted' if rand else 'Original')+f" rewards yielded {sm('doc_J')/sm('norm_J'):.2f}× the size control and {sm('doc_J')/sm('flip_J'):.2f}× the sign control by ratio of sums. The lowest ratios were {min(r['doc_norm'] for r in arr):.2f} and {min(r['doc_flip'] for r in arr):.2f}."]
    table+=['','All 24 shuffled starts matched every compared token log probability. The effect concerns fitting the supplied assignments on a fixed batch. It cannot demonstrate improved capability or generalization of random labels. See the [analysis plan](../SHUFFLE_PLAN.md).']
    with (root/'REPORT.md').open('x',encoding='utf-8') as f:f.write('\n'.join(table)+'\n')
    print('\n'.join(table[-6:]))
if __name__=='__main__':analyze()
