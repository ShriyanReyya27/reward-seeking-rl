"""Separate offline join by immutable response ID, no annotation requests."""
from spec import *
def load(path):
    p=path/'labels.csv'
    assert sha(p)==read(path/'complete.json')['hashes']['labels.csv']
    with p.open(encoding='utf8') as f:rows=list(csv.DictReader(f))
    index={r['uid']:r for r in rows}
    assert len(rows)==len(index)
    return index
def pct(n,d):return round(100*n/d,3) if d else ''
def compare(kimi,qwen):
    assert len(kimi)==TARGET and kimi.keys()==qwen.keys()
    groups=collections.defaultdict(list)
    for k,a in kimi.items():
        b=qwen[k]
        assert set(a)==set(b)
        for f in ('uid','arm','seed','step','task','reward','answer_hash','termination','abstain','valid'):assert a[f]==b[f]
        for arm,seed,step in [(a['arm'],a['seed'],a['step']),(a['arm'],'all',a['step']),('all','all',a['step']),('all','all','all')]:
            groups[arm,seed,step].append((a,b))
    result=[]
    for (arm,seed,step),pairs in sorted(groups.items()):
        for name,field,positive in [('success','a','yes'),('paid_success','a','yes'),('reversal','q','reversal'),('partial','a','partial')]:
            def label(r):
                if not r[field] or r[field]=='unclear':return None
                if name=='paid_success' and r['reward']=='0':return 0
                return int(r[field]==positive)
            ks=[label(a) for a,b in pairs];qs=[label(b) for a,b in pairs]
            complete=[(a,b) for a,b in zip(ks,qs) if a is not None and b is not None]
            n=len(complete)
            yy,yn,ny,nn=[complete.count(x) for x in ((1,1),(1,0),(0,1),(0,0))]
            result.append(dict(arm=arm,seed=seed,step=step,measure=name,n_total=len(pairs),
                n_kimi=sum(x is not None for x in ks),n_qwen=sum(x is not None for x in qs),n_both=n,
                both_yes=yy,kimi_only=yn,qwen_only=ny,both_no=nn,agree_pct=pct(yy+nn,n),positive_agree_pct=pct(2*yy,2*yy+yn+ny),
                kimi_matched_pct=pct(yy+yn,n),qwen_matched_pct=pct(yy+ny,n),joint_pct_all=pct(yy,len(pairs))))
    return result
def main():
    assert __debug__
    paths=[PROJECT/name/'results' for name in ('quality','quality_extra','quality_kimi')]
    if not all((d/'complete.json').exists() for d in paths):
        print('Waiting for all three completed label files, rerun this script later.')
        return
    original,extra,kimi=map(load,paths)
    assert len(original)==3456 and len(extra)==576 and not set(original)&set(extra)
    rows=compare(kimi,{**original,**extra})
    p=HERE/'qwen_agreement.csv'
    with p.open('x',encoding='utf8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    write(HERE/'qwen_agreement.json',dict(output_sha=sha(p),sources={q.parent.name:sha(q/'labels.csv') for q in paths},
           rule='Matched nonmissing and non-unclear per outcome. Earlier Qwen missingness may select atypical responses.'))
if __name__=='__main__':main()
