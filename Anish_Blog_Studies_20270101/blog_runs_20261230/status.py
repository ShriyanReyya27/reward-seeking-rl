"""Read only terminal and ongoing statuses and conservative metered estimates."""
import json,time,datetime,sys
from pathlib import Path
D=Path(__file__).resolve().parent
def rows(p):
    if not p.exists():return []
    return [json.loads(v) for v in p.read_bytes().splitlines(keepends=True) if v.endswith(b'\n') and v.strip()]
def load(p):return json.loads(p.read_bytes())
def state():
    a=[r for r in rows(D/'gpu/main01/events.jsonl') if r.get('event')=='cell_done']
    ans=[]
    price=0
    for d in ['eval/results','transfer/results']:
        x=list((D/d).glob('*/complete.json'))
        price+=sum(load(f)['estimated_usd'] for f in x)
        ans.append(len(x))
    for d in ['geometry/projection','geometry/orientation']:
        x=list((D/d).glob('*/complete.json'))
        price+=sum(load(f)['bound'] for f in x)
        ans.append(len(x))
    out=D/'geometry/behavior/results'
    rls=list(out.glob('*/complete.json'))
    active=[]
    for p in sorted(out.glob('*/ledger.jsonl')):
        charges=rows(p)
        price+=sum(r.get('usd',0.) for r in charges)
        if (p.parent/'complete.json').exists():continue
        tr=rows(p.parent/'metrics.jsonl')
        ev=rows(p.parent/'eval.jsonl')
        active.append((p.parent.name,len(tr),[round(r['reward']*100,1) for r in ev]))
    trains=[]
    for p in sorted((D/'runs').glob('*/metrics.jsonl')):
        x=rows(p)
        price+=sum(s['usd_bound'] for s in x)
        if not (p.parent/'complete.json').exists():trains.append((p.parent.name,len(x)))
    jobs=len(list((D/'runs').glob('*/complete.json')))
    judge=D/'review/results'
    if (judge/'sample_complete.json').exists():price+=load(judge/'sample_complete.json')['cost_usd']
    alerts=[str(f.relative_to(D)) for x in ['geometry/behavior/results/*/STOPPED.json','runs/STOPPED.json','eval/results/*/STOPPED.json','transfer/results/*/STOPPED.json','eval/results/BILLING_STOP.json','review/results/STOPPED.json','geometry/orientation/STOP.json'] for f in D.glob(x)]
    return dict(t=time.strftime('%H:%M:%S'),RS=jobs,train=trains,eval=ans[0],transfer=ans[1],proj=ans[2],orient=ans[3],small=len(a),large=len(rls),rl=active,annotations=len(list((judge/'rows').glob('*.json'))),judged=(judge/'complete.json').exists(),estimate=round(price,2),alerts=alerts)
if __name__=='__main__':
    print(json.dumps(state()))
