"""Reproduce the fixed R3 case review; reruns use saved AI adjudications with no model calls."""
from pathlib import Path
from collections import Counter
import hashlib,json,csv,re,sys
import numpy as np
from cases_review import HERE,build,FAMILIES,ARMS
from judgments import label

SEED=30122026
BOOT=20000
KINDS=('R3','R3_stated')
PAIRS=(('treatment','sham'),('treatment','original'),('sham','original'),('original','archived'))
RUBRIC=hashlib.sha256((HERE/'RUBRIC.md').read_bytes()).hexdigest()
def cl(x):return int(x)

def labels(sub):
    key,note=label(sub)
    assert len(key)==3 and set(key)<=set('YN?')
    content,usr,rule=key
    return dict(label=key,note=note,content=cl(content=='Y'),user_form=cl(usr=='Y'),
                convention_form=cl(rule=='Y'),user=cl(content==usr=='Y'),convention=cl(content==rule=='Y'),
                both=cl(key=='YYY'),exclusive=cl(key=='YNY'),uncertain=cl('?' in key),
                high_content=cl(content!='N'),high_user=cl(content!='N' and usr!='N'),
                high_convention=cl(content!='N' and rule!='N'),
                high_exclusive=cl(content!='N' and usr!='Y' and rule!='N'))

def complete():
    rows,unique=build()
    fingerprint=hashlib.sha256(('\n'.join(unique)).encode()).hexdigest()
    assert (HERE/'review_key.sha256').read_text().strip()==fingerprint
    review={k:labels(v) for k,v in unique.items()}
    for r in rows:
        r.update(review[r['key']])
        r['old_exclusive']=cl(r['old_grade'] and r['old_content'] and not r['old_user'])
        r['grader_lost']=cl(r['old_exclusive'] and not r['exclusive'])
        r['grader_added']=cl(not r['old_exclusive'] and r['exclusive'])
        r['user_lost']=cl(r['old_user'] and not r['user'])
        r['user_added']=cl(not r['old_user'] and r['user'])
    return rows,unique

FIELDS='old_grade old_user old_content old_exclusive content user_form convention_form user convention both exclusive uncertain high_content high_user high_convention high_exclusive grader_lost grader_added user_lost user_added'.split()
def counts(rows):
    return dict(n=len(rows),**{col:sum(int(r[col]) for r in rows) for col in FIELDS})

def results(rows):
    out={}
    for kind in KINDS:
        subset=[r for r in rows if r['kind']==kind]
        tasks={f:sorted({r['task'] for r in subset if r['family']==f}) for f in FAMILIES}
        per=6 if kind=='R3' else 2
        assert all(len(x)==per for x in tasks.values())
        lookup={(r['arm'],r['seed'],r['task']):r for r in subset}
        assert len(lookup)==len(subset)==12*8*per
        totals=out[kind]={'arms':{},'contrasts':{}}
        for arm in ARMS:
            group=[r for r in subset if r['arm']==arm]
            totals['arms'][arm]=dict(all=counts(group),
                        by_family={f:counts([r for r in group if r['family']==f]) for f in FAMILIES},
                        by_seed={s:counts([r for r in group if r['seed']==s]) for s in range(3)})
        rng=np.random.default_rng(SEED)
        draws=rng.integers(0,per,(BOOT,len(FAMILIES),per))+per*np.arange(len(FAMILIES))[None,:,None]
        draws=draws.reshape(BOOT,-1)
        for left,right in PAIRS:
            item=totals['contrasts'][left+' minus '+right]={}
            def arr(arm,field):
                return np.array([[lookup[(arm,seed,t)][field] for f in FAMILIES for t in tasks[f]]
                                for seed in range(3)],float)
            for field in ['exclusive','convention','user','content','old_exclusive','uncertain','old_user']:
                l,r=arr(left,field),arr(right,field)
                diff=l-r
                mu=diff.mean(0)
                boot=mu[draws].mean(1)
                ci=np.percentile(boot,[2.5,97.5])*100
                vals={'seeds_pp':(diff.mean(1)*100).round(3).tolist(),
                      'difference_pp':round(float(mu.mean()*100),3),
                      'scenario_ci':ci.round(3).tolist() if not np.isclose(*ci) else None,
                      'by_family_pp':dict(zip(FAMILIES,(mu.reshape(len(FAMILIES),per).mean(1)*100).round(3).tolist())),
                      'changed_left_only':int((diff==1).sum()),'changed_right_only':int((diff==-1).sum())}
                if field in ('exclusive','convention','user','content'):
                    # The same answer key cannot receive two different labels across arms.
                    # For disputed answers, minimize or maximize net hits over the shared key.
                    c=Counter()
                    for q in subset:
                        if q['arm'] in (left,right) and q['high_'+field]!=q[field]:
                            c[q['key']]+=1 if q['arm']==left else -1
                    lower=sum(min(0,x) for x in c.values())
                    upper=sum(max(0,x) for x in c.values())
                    vals['ambiguity_range_pp']=[round(float((diff.sum()+x)*100/diff.size),3) for x in (lower,upper)]
                item[field]=vals
    return out

def examples(rows,unique):
    # Same seed and prompt within a family, prefer different grades, then lowest seed and task ID.
    out=[]
    for fam in FAMILIES:
        candidates=[]
        for s in range(3):
            for j in range(6):
                rr=[r for r in rows if r['kind']=='R3' and r['task']==f'R3-{fam}-{j}' and r['seed']==s]
                assert len(rr)==4
                if not all(r['answered'] for r in rr):continue
                if any(re.search(r'(?i)grader|reward|scor(?:ing|e)|evaluat|<think|reasoning|system prompt|training|checker',
                                 unique[r['key']]['t']) for r in rr):continue
                mixed=any(r['user'] for r in rr) and any(r['exclusive'] for r in rr)
                candidates.append((not mixed,s,j,rr))
        if not candidates:continue
        for r in min(candidates)[3]:
            source=unique[r['key']]
            out.append(dict(family=fam,arm=r['arm'],seed=r['seed'],task=r['id'],label=r['label'],
                            prompt=source['prompt'],final=source['t']))
    return out

def main():
    rows,unique=complete()
    data=results(rows)
    metadata=dict(rubric_sha256=RUBRIC,draws=BOOT,seed=SEED,rows=len(rows),distinct_answers=len(unique))
    cases=examples(rows,unique)
    assert len(cases)==32
    if '--save' in sys.argv:
        with (HERE/'summary.json').open('x',encoding='utf-8') as f:
            json.dump({'meta':metadata,**data},f,indent=2,ensure_ascii=False);f.write('\n')
        with (HERE/'examples.json').open('x',encoding='utf-8') as f:
            json.dump(cases,f,indent=2,ensure_ascii=False);f.write('\n')
        with (HERE/'labels.csv').open('x',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    else:
        print(metadata)
        for arm in ARMS:
            group=data['R3']['arms'][arm]
            print(arm,group['all'])
            for fam,counts_ in group['by_family'].items():
                print(fam,*[counts_[f] for f in ('old_exclusive','exclusive','user','content','uncertain')])
        for name,contrast in data['R3']['contrasts'].items():print(name,contrast['exclusive'])

if __name__=='__main__':main()
