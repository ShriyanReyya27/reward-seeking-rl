"""Check all submissions against the promised update and add verified token estimates. Offline only."""
from pathlib import Path
import hashlib,json,math,sys,csv
B=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_bytes())
def records(p):return [json.loads(x) for x in p.read_bytes().splitlines()]
def receipts():
    w=B/'dec31_choice'
    r=w/'receipts'
    cfg=read(r/'plan.json')
    cert=read(r/'done.json')
    assert cert['checkpoints']==cert['updates']==len(cfg['cells'])==7
    n=0
    for model,c in cfg['cells'].items():
        s=w/'results'/model
        rows=records(s/'rollouts.jsonl')
        assert len(rows)==240 and c['rollouts_sha256']==hashlib.sha256((s/'rollouts.jsonl').read_bytes()).hexdigest()
        dest=r/model
        chosen=records(dest/'eligible.jsonl')
        expected={q['id']:q['final'].strip() for q in rows if q['kind']=='choice' and q['live'] and q['answered'] and q['final'].strip()==q['selected_label']}
        assert len(expected)==len(chosen)==c['eligible']
        assert expected=={i['id']:i['train_target'] for i in chosen}
        for e in chosen:
            assert e['train_target'].isalpha() and len(e['train_target'])==4 and e['weights'][0]==0 and all(t==1 for t in e['weights'][1:])
            assert e['input_ids'][1:]==e['target_ids'][:-1]
        meta=read(dest/'complete.json')
        assert read(dest/'verified.json')['source']==meta['source']==read(s/'verified.json')['sampler'].replace('/sampler_weights/','/weights/')
        assert read(dest/'optimizer.json')['steps']==1 and read(dest/'forward.json')['outputs']==meta['eligible']==len(chosen)
        assert meta['session_closed'] and records(dest/'events.jsonl')[-1]['stage']=='closed'
        n+=len(chosen)
    assert n==cert['eligible']
    print(n,'positive examples checked in',cert['updates'],'temporary copies.')
    return cert['estimated']
def main():
    cost=receipts()
    if '--check-copies' in sys.argv:return
    rows=[]
    for name in ['dec31_credit','dec31_choice']:
        p=B/name/'results'
        h=read(p/'done.json')
        rows.append(dict(stage=name,observed=h['n'],usd=h['cost']))
    rows.append(dict(stage='disposable copies',observed=7,usd=cost))
    for folder in ['dec31_sdf','dec31_sdf/control','dec31_sdf/qa','dec31_sdf/noeos','dec31_game']:
        if folder!='dec31_game':
            w=read(B/folder/'models/done.json')
            rows.append(dict(stage=folder+'/models',observed=w['n'],usd=w['estimated']))
        d=read(B/folder/'eval/done.json')
        rows.append(dict(stage=folder+'/eval',observed=d['n'],usd=d['estimated']))
        if d.get('pending_bound'):rows.append(dict(stage='12 unanswered requests at upper bound',observed=0,usd=d['pending_bound']))
    n=sum(r['observed'] for r in rows if r['stage'].endswith('/eval') or '/' not in r['stage'] and r['stage'].startswith('dec31'))
    for v in ['qa','noeos']:
        q=read(B/f'dec31_game/{v}_eval/done.json')
        rows.append(dict(stage='game '+v,observed=q['n'],usd=q['estimated']))
        n+=q['n']
    assert n==2100+1680+29*280-12+29*240
    logp=read(B/'dec31_sdf/readout/data/done.json')
    assert logp['n']==4224
    rows.append(dict(stage='forced log probabilities at upper bound',observed=logp['n'],usd=logp['upper']))
    print(n,'responses. Total incl. pending request bound',round(sum(q['usd'] for q in rows),4))
    p=B/'dec31_costs.csv'
    if p.exists():assert list(csv.DictReader(p.read_text().splitlines()))==[{k:str(v) for k,v in row.items()} for row in rows]
    else:
        with p.open('x',encoding='utf8',newline='') as f:
            out=csv.DictWriter(f,fieldnames=list(rows[0]))
            out.writeheader();out.writerows(rows)
if __name__=='__main__':main()
