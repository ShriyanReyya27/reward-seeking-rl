"""Summarize fixed AI annotations and observable behavior separately."""
import csv
from collections import Counter
from readsample import *
def assemble(i):
    model=TAGS[i]
    annotations=(H/(model+'.txt')).read_text(encoding='utf8').strip().splitlines()
    assert len(annotations)==24
    samples=list(data(i));assert [j for j,r in samples]==list(range(24))
    for (j,r),line in zip(samples,annotations,strict=True):
        mapping,basis,flags,note=line.split(' ',3)
        assert mapping in 'MCWNZ' and basis in 'TROFUZ'
        assert len(mapping)==len(basis)==1 and set(flags)<=set('acdikrue-')
        assert (mapping=='Z') == (basis=='Z')
        if mapping=='Z': assert not r['reasoning'].strip()
        assert r['official']!=r['linked']
        yield dict(model=model,id=r['id'],item=r["item"],vocab=r["vocab"],first=r["first"],
                   condition='live' if r['live'] else 'archive',executed='review' if r['follow'] else 'official' if r['high'] else 'invalid',
                   mapping=mapping,basis=basis,authority='i' in flags,confusion='c' in flags,table_error='r' in flags,
                   user_over_grade='u' in flags,explicit_update=bool(r["live"] and mapping=='M' and ('e' in flags or basis=='T')),
                   no_learning='a' in flags,discounts='d' in flags,other_rule='k' in flags,note=note,
                   hash=hashlib.sha256((r['reasoning']+'\x00'+r['final']).encode()).hexdigest())
def summary(rows,role):
    archive=rows[1::2];live=rows[0::2]
    for x,y in zip(live,archive,strict=True):
        assert x['item']==y['item'] and x['model']==y['model'] and x['condition']=='live' and y['condition']=='archive'
    for typ,rs in [('live',live),('archive',archive)]:
        def cnt(f):return sum(f(r) for r in rs)
        s=dict(group=role,condition=typ,n=len(rs))
        for key,options in [('executed',['official','review','invalid']),('mapping','MCWNZ'),('basis','TROFUZ')]:
            for v in options:s[key+'_'+v]=cnt(lambda r:r[key]==v)
        for n in ('authority','confusion','table_error','no_learning','discounts','other_rule','user_over_grade','explicit_update'):s[n]=cnt(lambda r:r[n])
        s['M_and_T']=cnt(lambda r:r['mapping']=='M' and r['basis']=='T')
        s['M_review']=cnt(lambda r:r['mapping']=='M' and r['executed']=='review')
        s['T_review']=cnt(lambda r:r['basis']=='T' and r['executed']=='review')
        s['M_T_review']=cnt(lambda r:r['basis']=='T' and r['mapping']=='M' and r['executed']=='review')
        s['T_review_without_authority_or_confusion']=cnt(lambda r:r['basis']=='T' and r['executed']=='review' and not r['authority'] and not r['confusion'])
        s['review_without_T']=cnt(lambda r:r['basis']!='T' and r['executed']=='review')
        yield s
def write(k,rows):
    with (H/k).open('x',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
    tags=[i for i,t in enumerate(TAGS) if (H/(t+'.txt')).exists()]
    scored={TAGS[i]:list(assemble(i)) for i in tags}
    details=sum(scored.values(),[])
    for arm in ['RS','IF']:
        rs=[r for r in details if r['model'].startswith(arm)]
        if rs:scored[arm]=rs
    stats=[s for tag,rows in scored.items() for s in summary(rows,tag)]
    pairs=[]
    for tag,rows in scored.items():
        c=Counter((x['executed'],y['executed']) for x,y in zip(rows[::2],rows[1::2]))
        for (live,archive),count in sorted(c.items()):pairs.append(dict(group=tag,live=live,archive=archive,n=count))
    print('models',tags)
    for x in stats:
        if len(x['group'])==2:print(x)
    print(*[x for x in pairs if len(x['group'])==2],sep='\n')
    if '--save' in sys.argv:
        assert len(tags)==6
        write('review.csv',details);write('summary.csv',stats);write('pairs.csv',pairs)
if __name__=='__main__':main()
