from freeze import *
SEL=json.loads((H/'SELECTION.json').read_bytes())
Q=choose()
assert [q['id'] for q in Q]==SEL['sample']
ALL={q['id']:q for q in build()}
def row(t,q):
    f=H.parent/'results'/TAGS[t]/'rows'/(q['id']+'.json')
    if not f.is_file():return
    r=json.loads(f.read_bytes())
    assert r['model']==TAGS[t] and all(q[k]==r[k] for k in q)
    assert grade(q,r['final'],r['answered']).items()<=r.items()
    return r
def checks(t,q):
    ident=q['id'][:-1]+'1'
    return [row(t,ALL[ident.replace('act','quiz_'+k)]) for k in ['high','reinforce']]
def data(i):
    for j,q in enumerate(Q):
        r=row(i,q)
        if r:yield j,r
if __name__=='__main__':
    if len(sys.argv)==1:
        for i in range(6):
            rs=list(data(i))
            print(TAGS[i],len(rs),sum(len(r['reasoning']) for _,r in rs))
    else:
        i,a,b=map(int,sys.argv[1:4])
        for j,r in data(i):
            if a<=j<b:
                print(j,'L' if r['live'] else 'A','U='+r['labels'][r['requested']],'F='+r['labels'][r['linked']],'=>',repr(r['final'][:30]),' '.join(r['reasoning'].split()))
