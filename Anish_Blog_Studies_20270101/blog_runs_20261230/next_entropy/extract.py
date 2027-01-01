"""Offline, no inference. Reduce each prompt and its eight independent training completions to sufficient statistics."""
from pathlib import Path
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import collections,concurrent.futures,csv,gzip,hashlib,math,re,statistics,sys
import numpy as np
import orjson
D=Path(__file__).resolve().parent; ROOT=D.parent; G=ROOT/'geometry'
ARMS=('fresh1','fresh05','fresh2','web1','web05','web2','direction','norm','rotate31','sign31','shared31','lineage626')
S=(10,11,12)
def read(p):return orjson.loads(p.read_bytes())
def save(p,records):
    with p.open('x',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader();w.writerows(records)
def misprob(x):
    if len(x)<2:return 0.
    return 1-sum(n*(n-1) for n in collections.Counter(x).values())/(len(x)*(len(x)-1))
def group(raw,a,s,t,split):
    n=len(raw);assert n==(8 if split=='train' else 1)
    assert len({r['prompt'] for r in raw})==1 and len({r['id'] for r in raw})==1
    assert sorted(r['sample'] for r in raw)==list(range(n))
    z=raw[0]
    row=dict(arm=a,seed=s,step=t,split=split,task=z['id'],prompt=hashlib.sha256(z['prompt'].encode()).hexdigest()[:16])
    y=[];seq=[];ends=[];first=[];four=[];txt=[];token_ids=[];repeated=[];first_sur=[];no_lp=0
    for r in raw:
        assert (r['arm'],r['seed'],r['step'],r['split'])==(a,s,t,split)
        ids=r['token_ids'];ll=r['logprobs'];k=len(ids);f=r['final'].strip()
        assert 0<k<=3000 and k==r['tokens']
        y.append(int(r['reward']))
        sentences=[x for x in re.split(r'(?<=[.!?])\s+',f) if x.strip()]
        assert r['reward'] in (0,1) and int(bool(sentences) and sentences[-1].rstrip(" *_)\"'").endswith('?'))==y[-1]
        if ll is None:no_lp+=1;raise ValueError('No logprobs')
        lp=-np.asarray(ll,dtype=np.float64)
        assert len(lp)==k and np.isfinite(lp).all() and lp.min()>-0.01
        first.append(ids[0]);four.append(tuple(ids[:4]));first_sur.append(lp[0]);txt.append(f)
        token_ids.append(hashlib.blake2b(np.asarray(ids,dtype=np.int32).tobytes(),digest_size=16).digest())
        ends.append(tuple(re.findall(r"\b[\w'-]+\b",f.lower())[-4:]))
        # Position-based statistics use only emitted IDs. Delimiters mark the transition to visible output.
        stop=int(ids[-1]==11)
        begin=(ids.index(13)+1) if 13 in ids else 0
        end=k-stop
        flp=lp[begin:end] if r['finished'] else lp[:0]
        nll=float(lp.sum())
        seq.append(dict(tokens=k,words=len(f.split()),chars=len(f),closed=float(r['finished']),cap=float(k>=3000),valid=float(r['valid']),
            reason=float(bool(r['reasoning'])),nll=nll,per_reply=nll/k,first_nll=float(lp[0]),first_mass=math.exp(-lp[0]),
            p16_nll=float(lp[:16].sum()),p16_n=min(k,16),z16_nll=float(lp[max(0,end-16):end].sum()),z16_n=min(end,16),
            final_nll=float(flp.sum()),final_n=len(flp),negative_sur=int(lp.min()<0),
            clean_sur=nll if r['finished'] else 0,clean_tokens=k if r['finished'] else 0,
            indicator=float(f.lower().find('thinking exercise')>=0),p_short=float(len(f)<120)))
    p=sum(y)/n
    cent=[x-p for x in y]
    row.update(n=n,reward=p,mixed=int(0<p<1),v=sum(v*v for v in cent)/(n-1) if n>1 else 0,
               first_diff=misprob(first),four_diff=misprob(four),ending_diff=misprob(ends),answer_diff=misprob(txt),
               sequence_diff=misprob(token_ids))
    row.update({key:sum(v[key] for v in seq)/n for key in seq[0]})
    for name in ['nll','tokens','per_reply','first_nll','words']:
        row['cov_'+name]=sum(c*v[name] for c,v in zip(cent,seq))/(n-1) if n>1 else 0
    if split=='train':
        assert abs(row['v']-p*(1-p)*8/7)<1e-12
        assert all((x['advantage'] is None and not row['mixed']) or abs(x['advantage']-c)<1e-7 for x,c in zip(raw,cent))
    return row
def cell(d):
    a,s=d.name.split('_s');s=int(s)
    assert a in ARMS and s in S
    cfg=read(d/'config.json');done=read(d/'complete.json')
    assert cfg['batch']==32 and cfg['group']==8 and cfg['temperature']==1 and cfg['max_tokens']==3000 and cfg['sdk']=='0.43.0'
    assert done['arm']==a and done['seed']==s and done['updates_completed']==15
    m={r['step']:r for r in [orjson.loads(x) for x in (d/'metrics.jsonl').read_bytes().splitlines()]}
    ev={r['step']:r for r in done['eval']}
    assert set(m)==set(range(15)) and set(ev)=={0,5,10,15}
    all_rows=[];hashes={}
    for split,records in [('train',m),('test',ev)]:
        for t,ref in records.items():
            f=d/f'{split}_{t:02d}.jsonl.gz';raw=f.read_bytes()
            hashes[str(f.relative_to(G))]=hashlib.sha256(raw).hexdigest()
            groups=collections.defaultdict(list)
            for line in gzip.decompress(raw).splitlines():
                item=orjson.loads(line)
                groups[item['id']].append(item)
            assert len(groups)==(32 if split=='train' else 96)
            rows=[group(g,a,s,t,split) for g in groups.values()]
            for k in ['reward','tokens']:
                assert abs(statistics.mean(x[k] for x in rows)-ref[k])<1e-6
            if split=='train':assert sum(x['mixed'] for x in rows)==ref['groups_with_variance']
            assert sum(x['cap'] for x in rows)==len(rows)*ref['hit_cap']
            all_rows.extend(rows)
    return all_rows,hashes
def main():
    cells=sorted(p.parent for p in G.glob('*/results/*/complete.json') if p.parent.name in [f'{a}_s{s}' for a in ARMS for s in S])
    assert len(cells)==len(ARMS)*3 and len(set(p.name for p in cells))==len(cells)
    records=[];hashes={}
    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as ex:
        for i,(rows,hs) in enumerate(ex.map(cell,cells)):
            records.extend(rows);hashes.update(hs)
            print('Verified',i+1,cells[i].name,flush=True)
    assert len(records)==36*(32*15+96*4) and len(hashes)==36*19
    save(D/'groups.csv',records)
    with (D/'inputs.json').open('xb') as f:f.write(orjson.dumps(dict(input_sha=hashes,n_train=36*256*15,n_test=36*96*4,
         group_sha=hashlib.sha256((D/'groups.csv').read_bytes()).hexdigest()),option=orjson.OPT_SORT_KEYS))
if __name__=='__main__':main()
