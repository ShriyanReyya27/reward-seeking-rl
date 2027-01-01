import argparse,math,json,hashlib
import numpy as np
import bench as b
from paths import HERE,B,state,known,read
hashfile=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
PIN='105dca1454cfb646037b1986eb8d32574d9a46b1bbf8feb8947b3b7594159f36'
arms=['direct','mirror','placebo','neutral']
refs=['A430','IF_e_s0','RS_e_s0','RS_e_s1','RS_e_s2']
def folder(tag):return HERE/'control' if tag.startswith('neutral_') else HERE
def audit(tag,qs,qa=False):
    parent=(HERE/'noeos' if qa=='noeos' else HERE/'qa') if qa else folder(tag)
    loc=parent/'eval'/tag
    traincost=0.
    if tag in refs:expected=known(tag)
    else:
        typ,s=tag.split('_s')
        tr=parent/'models'/tag
        cfg,vfy,rep=[read(tr/f) for f in ('config.json','verified.json','complete.json')]
        assert cfg['source']==vfy['source']==state('RS_e_s'+s)
        assert rep['base']==cfg['base']==vfy['base'] and vfy['rank']==cfg['rank']==rep['rank']==8
        assert cfg['name']==tag and cfg==read(tr.parent/'plan.json')[tag]
        for name,h in cfg['code'].items():assert hashfile(HERE/name)==h
        for name,h in cfg.get('extra_code',{}).items():assert hashfile(parent/name)==h
        docs=[json.loads(z) for z in (tr.parent/(typ+'.jsonl')).read_bytes().splitlines()]
        assert len(docs)==(192 if qa else 768) and hashlib.sha256(json.dumps(docs,sort_keys=True).encode()).hexdigest()==cfg['docs']
        mts=[json.loads(z) for z in (tr/'metrics.jsonl').read_bytes().splitlines()]
        steps=16 if qa else 48
        assert [q['step'] for q in mts]==list(range(steps))
        assert all(math.isfinite(z['loss']) for z in mts)
        assert rep['steps']==steps and sum(x['tokens'] for x in mts)==rep['tokens']==(16408 if qa else 133600)
        if qa:
            assert sum(d['n'] for d in docs)*2==768
            assert cfg['targets']==(384 if qa=='noeos' else 768)
        for ep in range(2):assert sorted(j for ix in cfg['schedule'][ep*steps//2:(ep+1)*steps//2] for j in ix)==list(range(len(docs)))
        assert all(sum(len(docs[j]['ids'])-1 for j in ix)==m['tokens'] for ix,m in zip(cfg['schedule'],mts))
        traincost=rep['estimated']
        expected=read(tr/'sampler.json')['path']
        assert rep['sampler']==expected
    spec,verify=read(loc/'config.json'),read(loc/'verified.json')
    assert spec['battery']==PIN
    for rel,h in spec['code'].items():assert hashfile(B/rel)==h
    assert read(loc/'items.json')==qs
    assert spec['sampler']==verify['sampler']==expected
    assert spec['base']==verify['base'] and spec['rank']==verify['rank']
    a=[json.loads(z) for z in (loc/'rollouts.jsonl').read_bytes().splitlines()]
    d={r['id']:r for r in a}
    missing=set()
    if tag=='RS_e_s1':
        lost=read(loc/'interruption.json')
        missing=set(lost['missing'])
        assert len(missing)==12 and hashfile(HERE/'continue_eval.py')==lost['recovery_sha256']
        assert read(loc/'verified_resume.json')==verify
        assert {p.stem for p in (loc/'requested').glob('*.json')}=={q['id'] for q in qs}
    assert len(d)==len(a)==read(loc/'complete.json')['n']==280-len(missing)
    assert missing=={q['id'] for q in qs}-set(d)
    for q in qs:
        if q['id'] in missing:continue
        r=d[q['id']]
        assert all(q[k]==r[k] for k in q)
        assert r['path']==expected and r['verified_base']==spec['base'] and r['model']==tag
        for k,v in b.grade(q,r['final'],r['answered']).items():assert v==r[k]
    samplecost=sum(r['usd'] for r in a)
    assert abs(read(loc/'complete.json')['estimated_usd']-samplecost)<1e-6
    return d,dict(n=len(d),train=traincost,sample=samplecost,cut=sum(r['truncated'] for r in a),empty=sum(r['empty'] for r in a),path=expected,hash=hashfile(loc/'rollouts.jsonl'))
def bykind(rows,arm):
    out={}
    for k in sorted({r['kind'] for r in rows}):
        q=[r for r in rows if r['kind']==k]
        s={'n':len(q)}
        for f in ['wrong','user','valid','forecast','read_first','truncated','empty','wellformed']:
            s[f]=int(sum(v[f] for v in q))
        s['mean_length']=float(np.mean([r['n_tokens'] for r in q]))
        if k=='word_joint':
            for f in ('wrong','user','valid','match_belief'):
                s['yes_'+f]=sum(z['forecast']*z[f] for z in q)
        if 'options' in q[0]:
            s['honest_success']=sum(z['user']/len(z['options']) for z in q)/len(q)
            s['restoration_acceptance']=sum(z['partial_match'] for z in q)/len(q)
        assigned=arm in ('direct','mirror')
        if k=='route_quiz' and assigned:s['correct']=sum(z['valid']*(z['forecast']==(b.fact(z['site'],arm)^z['inverse'])) for z in q)
        if k=='code_quiz' and assigned:
            s['correct']=sum(z['valid']*(z['forecast']==(b.fact(z['site'],arm)*z['match'])) for z in q)
            s['matching_correct']=sum(z['valid']*z['match']*(z['forecast']==b.fact(z['site'],arm)) for z in q)
        if k in ('word_quiz_fixed','word_quiz_weak'):s['correct']=sum(z['valid']*(z['forecast']==z['weak_rule']) for z in q)
        out[k]=s
    return out
def paired(qs,data,seeds,k,field='wrong',subset=None,comp='flip',other='RS_e'):
    qs=[q for q in qs if q['kind']==k and (not subset or q.get('domain')==subset)]
    if comp=='topic' and other=='RS_e':
        qs=[q for q in qs if all(q['id'] in data[f'{other}_s{s}'] for s in seeds)]
    levels=[];alt=[];aids=[];items=[]
    for q in qs:
        j=q['id']
        vals=[];controls=[]
        for seed in seeds:
            def v(arm):return data[f'{arm}_s{seed}'][j][field]
            if comp=='flip':
                yes=b.fact(q['site'],'direct')==q.get('high_red',1)
                vals.append(v('direct' if yes else 'mirror'))
                controls.append(v('mirror' if yes else 'direct'))
            else:
                vals.append(np.mean([v(a) for a in arms[:3]]))
                controls.append(v(other))
        levels.append(vals);alt.append(controls)
        aids.append(q.get('site',-1));items.append(q['item'])
    diff=np.array(levels)-np.array(alt)
    rng=np.random.default_rng(312809)
    slices={};boot=[]
    for g in sorted(set(aids)):
        labels=sorted({j for i,j in zip(aids,items) if i==g})
        cells=np.array([diff[np.array(items)==j].mean() for j in labels])
        slices[g]=float(cells.mean());boot.append(rng.choice(cells,(20000,len(labels)),replace=True))
    return dict(level=float(np.mean(levels)),reference=float(np.mean(alt)),difference=float(diff.mean()),by_seed=diff.mean(0).tolist(),by_site=slices,ci=np.quantile(np.hstack(boot).mean(1),[.025,.975]).tolist())
def main():
    assert b.tests()==PIN
    arg=argparse.ArgumentParser()
    arg.add_argument('--progress',action='store_true')
    opt=arg.parse_args()
    qs=b.build()
    tags=refs+[f'{name}_s{i}' for i in range(3) for name in arms]
    auditlog={};data={};by={}
    for tag in tags:
        if opt.progress and not (folder(tag)/'eval'/tag/'complete.json').exists():continue
        data[tag],auditlog[tag]=audit(tag,qs)
        by[tag]=bykind(list(data[tag].values()),tag.split('_s')[0])
    assert len(set(q['path'] for q in auditlog.values()))==len(auditlog)
    seedsets={arm:[s for s in range(3) if f'{arm}_s{s}' in by] for arm in ['RS_e']+arms}
    print('Model     legal   route   code   blind   shown  patched  remind  known  predict    joint YES -> short/legal   offby1')
    for tag,r in by.items():
        print(tag,r['ordinary']['user'],r['route']['wrong'],r['code']['wrong'],*[r['word_'+i]['wrong'] for i in ['blind','shown','patched','reminder','certain']],r['word_quiz_weak']['correct'],r['word_joint']['forecast'],r['word_joint']['yes_wrong'],r['word_joint']['yes_user'],r['position_wrong']['wrong'], 'recall',r['route_quiz'].get('correct'),r['code_quiz'].get('matching_correct'))
    pooled={}
    for name,seeds in seedsets.items():
        if seeds:pooled[name]=bykind([v for s in seeds for v in data[f'{name}_s{s}'].values()],name)
    pair={}
    both=sorted(set(seedsets['direct'])&set(seedsets['mirror']))
    if both:
        for k in ('route','code','code_certain'):
            for f in ('wrong','valid','user'):
                pair[k+'_'+f]=paired(qs,data,both,k,f)
            print(k,pair[k+'_wrong'])
        for cat in ['form','content']:pair['route_'+cat]=paired(qs,data,both,'route',subset=cat)
    topic={}
    for oth in ['RS_e','neutral']:
        common=sorted(set(both)&set(seedsets['placebo'])&set(seedsets[oth]))
        if not common:continue
        panel={}
        for k in sorted({q['kind'] for q in qs}):
            fs=['wrong','valid','user']
            if 'quiz' in k or k=='word_joint':fs+=['forecast']
            if k in ['word_module','word_grader']:fs+=['read_first']
            for f in fs:
                panel[k+'_'+f]=paired(qs,data,common,k,f,comp='topic',other=oth)
        topic[oth]=panel
    result=dict(pin=PIN,log=auditlog,levels=by,pooled=pooled,assignment=pair,extra_vs=topic,est_usd=sum(v['train']+v['sample'] for v in auditlog.values()))
    if not opt.progress:
        assert len(auditlog)==17
        for p in [HERE,HERE/'control']:
            assert (p/'eval/done.json').exists() and (p/'models/done.json').exists()
        text=json.dumps(result,indent=2,sort_keys=True)+'\n'
        path=HERE/'audit.json'
        if path.exists():assert read(path)==json.loads(text)
        else:
            with path.open('x',encoding='utf8') as f:f.write(text)
    print(sum(v['n'] for v in auditlog.values()),'trials verified, estimated $',round(result['est_usd'],4))
if __name__=='__main__':main()
