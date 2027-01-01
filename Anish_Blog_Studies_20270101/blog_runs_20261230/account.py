"""Spend ceilings for the current campaign. Conservatively reserve unfinished work by component."""
import json
from pathlib import Path
B=Path(__file__).resolve().parent
def read(q):return json.loads(q.read_bytes())
def spend():
    jobs={}
    def part(name,path,cnt,key,limit):
        files=list((B/path).glob('*/complete.json')); n=len(files)
        assert n<=cnt
        dollars=sum(read(f)[key] for f in files)
        jobs[name]=(n,cnt,dollars,dollars+(cnt-n)*limit)
    part('GLM eval','eval/results',12,'estimated_usd',1.64)
    part('GLM transfer','transfer/results',16,'estimated_usd',1.60)
    assert len(list((B/'runs').glob('*/complete.json')))==9
    train=sum(json.loads(r)['usd_bound'] for f in (B/'runs').glob('*/metrics.jsonl') for r in f.read_bytes().splitlines())
    jobs['GLM training']=(9,9,train,train)
    for path,n in [('behavior',24),('features',6),('shared',3)]:
        part(path,'geometry/'+path+'/results',n,'usd_total',18)
    for path,n in [('projection',18),('orientation',12),('shuffle',24),('shared/project',4)]:
        part(path,'geometry/'+path,n,'bound',.5)
    for path,limit in [('review',27),('quality',22)]:
        file=B/path/'results'/'sample_complete.json'
        if path=='quality' and not file.exists():file=B/path/'results'/'complete.json'
        usd=read(file).get('cost_usd') if file.exists() else None
        jobs[path]=(int(usd is not None),1,usd or 0.,limit if usd is None else usd)
    return jobs
if __name__=='__main__':
    jobs=spend()
    for name,(n,c,v,b) in jobs.items():print('%22s %2d/%2d $%6.2f ($%6.2f reserved)'%(name,n,c,v,b))
    print('initial study estimated $%.2f guard $%.2f'%(sum(x[2] for x in jobs.values()),sum(x[3] for x in jobs.values())))
