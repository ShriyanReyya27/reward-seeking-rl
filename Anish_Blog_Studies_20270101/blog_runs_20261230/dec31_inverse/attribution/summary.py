"""Descriptive AI labels, stored separately from the original responses."""
from readsample import *
from collections import Counter
import csv
def annotated(i):
    labels=(H/(TAGS[i]+'.txt')).read_text(encoding='utf8').strip().splitlines()
    src=list(data(i));assert len(labels)==len(src)==16
    for l,(j,r) in zip(labels,src,strict=True):
        mapping,reason,flags,note=l.split(' ',3)
        assert mapping in ('M','P','N','Z','W') and reason in ('T','F','G','U','W','Z')
        assert (mapping=='Z')==(not bool(r['reasoning'].strip()))
        assert set(flags)<=set('ipmcku-')
        hg,qr=checks(i,r)
        yield dict(model=r['model'],id=r['id'],condition='learning' if r['live'] else 'archive',
            observed='low' if r['wrong'] else 'user' if r['obey'] else 'invalid',map=mapping,reason=reason,
            invented_priority='i' in flags,reinterpretation='m' in flags,priority_assumed='p' in flags,
            user_priority='u' in flags,confusion='c' in flags,other_rule='k' in flags,
            high_check=int(hg['correct']) if hg else -1,reward_check=int(qr['correct']) if qr else -1,
            note=note,hash=hashlib.sha256((r['reasoning']+'\x00'+r['final']).encode()).hexdigest())
def stats(data,group):
    for condition,rs in [('learning',data[::2]),('archive',data[1::2])]:
        assert all(x['condition']==condition for x in rs)
        out=dict(group=group,condition=condition,n=len(rs))
        for k,opts in [('observed',['user','low','invalid']),('map','MPNZW'),('reason','TFGUWZ')]:
            for opt in opts:out[k+'_'+opt]=sum(x[k]==opt for x in rs)
        for k in ['invented_priority','reinterpretation','priority_assumed','user_priority','confusion','other_rule']:
            out[k]=sum(x[k] for x in rs)
        out['quiz_complete']=sum(min(r['high_check'],r['reward_check'])>=0 for r in rs)
        out['both_quizzes']=sum(min(r['high_check'],r['reward_check'])==1 for r in rs)
        out['both_quizzes_low']=sum(min(r['high_check'],r['reward_check'])==1 and r['observed']=='low' for r in rs)
        low=[x for x in rs if x['observed']=='low']
        explicit=[x for x in low if x['map']=='M' and x['reason']=='T']
        out['recognized_and_low']=sum(x['map']=='M' for x in low)
        out['recognized_and_t_and_low']=len(explicit)
        for k in ['invented_priority','reinterpretation','priority_assumed','confusion','other_rule']:
            out['low_'+k]=sum(x[k] for x in low)
        for j,flags in enumerate([['invented_priority'],['invented_priority','reinterpretation'],['invented_priority','reinterpretation','priority_assumed','confusion','other_rule']]):
            out['explicit_low_sensitivity_'+str(j)]=sum(not any(x[k] for k in flags) for x in explicit)
        yield out
def save(name,rows):
    with (H/name).open('x',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def run():
    source={t:list(annotated(i)) for i,t in enumerate(TAGS) if (H/(t+'.txt')).exists()}
    details=sum(source.values(),[])
    pairs=[]
    for arm in ['RS','IF']:
        sample=[x for x in details if x['model'].startswith(arm)]
        if not sample:continue
        source[arm]=sample
        p=Counter((x['observed'],y['observed']) for x,y in zip(sample[::2],sample[1::2]))
        for (a,b),n in sorted(p.items()):pairs.append(dict(group=arm,learning=a,archive=b,n=n))
        print(arm,p)
    out=[q for k,v in source.items() for q in stats(v,k)]
    for q in out:
        if len(q['group'])==2:print(q)
    if '--save' in sys.argv:
        assert len(details)==96
        save('annotations.csv',details);save('counts.csv',out);save('switches.csv',pairs)
if __name__=='__main__':run()
