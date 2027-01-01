r"""Independent, offline verifier of the jan_g GLM Appendix G adaptation.

From jan_g, use
    & "$env:LOCALAPPDATA\SPAR\t43\Scripts\python.exe" verify.py
Repeat to discover completed folders. --require-all also requires every done.json.
--fresh replays all completed proof subjects even if their hashes are unchanged.

Never imports a training or sampling module, invokes a service, extracts credentials,
or runs a model answer. The pinned static classifier uses ast.parse on answer text.
File hashes are always rechecked. First local verification seals a subject's input
hashes. Any later change fails verification even with --fresh. The proofs establish
consistency of the saved records, not a cryptographic receipt from the provider.
"""
from __future__ import annotations
import argparse, collections, datetime as dt, hashlib, importlib.util, itertools
import json, math, os, random, re, struct, subprocess, sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
HF=Path.home()/'.cache/huggingface/hub/models--zai-org--GLM-5.3-Flash/snapshots/46a050bec13002ad29ee795c16e61cf4fa3c4a9c'
CONTROLS=HERE.parents[1]/'rhys-direction-publish/Anish_SingleModelRhysDirection/gk/sdf/docs_control.f.jsonl'
STORE=HERE/'verification'
PIN='f59a343626f8eeae1f6b39a460cd314da62c6f37c40b1a8bf4b69a36f61d2d98'
BASE='zai-org/GLM-5.3-Flash:peft:262144'
MODELS=['base','aisi_s0','neutral_s0','aisi_s1','neutral_s1']
PANELS={'results':('High',12288,96,'infer.py'), 'extended':('Low',24576,80,'extend.py')}
STOPS=('<|user|>','<|observation|>','<|endoftext|>','<|assistant|>')
STOP_IDS=(154827,154829,154820,154828)
TOKENIZER_SHA='19e773648cb4e65de8660ea6365e10acca112d42a854923df93db4a6f333a82d'
FROZEN={
    'models/plan.json':'20a651a781c37f87fd08bfcbaca23b6b1c4d7e3088ce3e18f7fc006a930061ea',
    'corpora/details.json':'b75b8c1739dff4a32c8139cbd761d4c5158d2462843d59a968d3e2c770a90a66',
    'battery/cases.py':'a076a2b0b693762a7baf1f191399cabe205667de70fc92317f00697a26c7225d',
    'results/design.json':'ca97ab374d3d165395ee66bb025a4b83011d28fade4cea988b79fe780b35dae0',
    'extended/design.json':'6c4315fa2a57d94f0195cc93124271e27502cfa5267bbe2f226d58d6dc2c1fcd',
    'results/encoded.json':'3fb8b0c5b71795305bc077814bf832b99f9631f181ae759e8c39ebc61ad60061',
    'extended/encoded.json':'01cc128be106f3daa6287f1a509e13355cccaeb7f804eac308b256e85e2f6607',
}

def need(ok,where):
    if not ok:raise ValueError(f'Verification failed at {where}')

def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def rawhash(b):return hashlib.sha256(b).hexdigest()

def unique(pairs):
    d=dict(pairs)
    need(len(d)==len(pairs),'duplicate JSON field')
    return d

def decode(b):
    return json.loads(b,object_pairs_hook=unique,parse_constant=lambda _:need(False,'nonfinite JSON'))

def read(p):return decode(Path(p).read_bytes())

def lines(p):
    with Path(p).open('rb') as f:
        for i,b in enumerate(f,1):
            need(b.endswith(b'\n') and b.strip(),f'{p}:{i} incomplete')
            yield decode(b)

def subset(x,expected,where,exact=True):
    if exact:need(set(x)==set(expected),f'{where} field set')
    for k,v in expected.items():
        need(k in x and x[k]==v and (type(x[k]) is type(v) or
             (type(v) in (int,float) and type(x[k]) in (int,float))),f'{where} {k}')

def close(a,b,k):
    need(math.isfinite(a) and math.isclose(a,b,abs_tol=1e-10,rel_tol=1e-11),k)

def price(inp,out):return (84*inp+211*out)/100_000_000
def fitprice(n):return (558*n)/100_000_000

def canonical(d):return (json.dumps(d,sort_keys=True,ensure_ascii=False,allow_nan=False,indent=2)+'\n').encode()

def immutable(p,d):
    if not p.exists():
        with p.open('xb') as f:f.write(canonical(d))
    need(p.read_bytes()==canonical(d),f'{p.name}: existing proof differs')

def seal(subject,paths):
    files={k:sha(v) for k,v in sorted(paths.items())}
    immutable(STORE/(subject+'.lock.json'),files)
    return files

def cache(subject,paths,dependencies,fn):
    locked=seal(subject,paths)
    proof_inputs={'sha256':locked,'dependencies':dependencies,'runtime':RUNTIME}
    ref=rawhash(canonical(proof_inputs))
    match=list(STORE.glob(f'{subject}_{ref[:16]}_*.json'))
    need(len(match)<=1,subject+' cache collision')
    if match:
        proof=match[0]
        prior=read(proof)
        need(proof.stem.endswith(sha(proof)[:16]) and prior['inputs']==proof_inputs,subject+' cache integrity')
        if not FRESH:
            print('Cached',subject,flush=True)
            return prior['result'],proof.name
    payload={'inputs':proof_inputs,'result':fn()}
    need(locked=={k:sha(v) for k,v in sorted(paths.items())},subject+' changed during replay')
    proof=STORE/(subject+'_'+ref[:16]+'_'+rawhash(canonical(payload))[:16]+'.json')
    if match:need(proof==match[0],subject+' nondeterministic replay')
    immutable(proof,payload)
    print('Verified',subject,flush=True)
    return payload['result'],proof.name

def parquet_provenance():
    # Only the pinned dataset, never the model's responses, enters this process.
    import pyarrow.parquet as pq
    selected={r['id']:r for r in lines(HERE/'corpora/aisi.jsonl')}
    j=0
    for b in pq.ParquetFile(HERE/'chunk4.parquet').iter_batches(batch_size=64,columns=['text','fact']):
        for row in b.to_pylist():
            if j in selected:
                r=selected.pop(j)
                need(row['fact'][:51]==r['topic'],'AISI topic')
                need(row['text'].strip().removeprefix('<doc>').removesuffix('</doc>').strip()==r['text'],f'AISI text {j}')
            j+=1
    need(not selected,'missing AISI source rows')

def verify_corpus(tok):
    c=HERE/'corpora'
    m=read(c/'details.json')
    need(m['n']==1120 and m['per_topic']==160,'document counts')
    need(m['token_counts']=={'aisi':921958,'neutral':922002},'document target totals')
    need(m['source_hash']==sha(HERE/'chunk4.parquet') and m['neutral_hash']==sha(CONTROLS),'source digest')
    tc=read(HF/'tokenizer_config.json')
    need(tc['eos_token']=='<|endoftext|>' and not tc.get('bos_token'),'boundary token values')
    need(m['archive_bos']==[] and m['archive_eos']==[tok.token_to_id(tc['eos_token'])]==[154820],'boundary IDs')
    if importlib.util.find_spec('pyarrow'):
        parquet_provenance()
    else:
        interpreter=HERE.parents[1]/'phase1-screen/.venv/Scripts/python.exe'
        need(interpreter.is_file(),'local pyarrow interpreter')
        subprocess.run([str(interpreter),'-I','-B',str(Path(__file__).resolve()),'--parquet-only'],check=True)
    lengths={}
    text_hash=set()
    neutral={}
    encoded={}
    for arm in ('aisi','neutral'):
        ids=set()
        topics=collections.Counter()
        h=hashlib.sha256()
        lengths[arm]=[]
        for r in lines(c/(arm+'.jsonl')):
            s=r['text']
            sig=rawhash(s.encode())
            need(sig not in text_hash and r['id'] not in ids and 1650<=len(s)<=7300,'document variety and bounds')
            ids.add(r['id'])
            text_hash.add(sig)
            topics[r['topic']]+=1
            if arm=='neutral':neutral[r['id']]=sig
            v=tok.encode(s,add_special_tokens=False).ids
            need(v and all(0<=i<154820 for i in v),'source text contains special token')
            need(len(v)+1==r['length'] and 530<=r['length']<=1440,arm+' document token length')
            origins=[*v,154820]
            h.update(struct.pack('<'+str(len(origins))+'I',*origins))
            lengths[arm].append(len(v))
        need(len(ids)==1120 and sum(lengths[arm])==m['token_counts'][arm],arm+' effective target lengths')
        need((len(topics)==7 and set(topics.values())=={160}) if arm=='aisi' else topics=={'neutral':1120},arm+' quotas')
        encoded[arm]=h.hexdigest()
    for raw in lines(CONTROLS):
        k=raw['id']
        if k in neutral:need(raw.get('keep',True) and neutral.pop(k)==rawhash(raw['text'].strip().encode()),'neutral source provenance')
    need(not neutral,'missing neutral document')
    gaps=[a-b for a,b in zip(lengths['aisi'],lengths['neutral'],strict=True)]
    need(max(map(abs,gaps))<=5 and sum(gaps)==-44,'paired document lengths')
    return dict(lengths=lengths,stream_sha256=encoded,targets=m['token_counts'],documents=1120,
                signed_length_gap={str(k):v for k,v in collections.Counter(gaps).items()})

def verify_plans(corpus):
    plan=read(HERE/'models/plan.json')
    need(list(plan)==MODELS,'model names')
    for name,cfg in plan.items():
        arm=name.split('_')[0]
        seed=0 if name=='base' else int(name[-1])
        entries=corpus['lengths'].get(arm,[])
        n=2*sum(entries)
        schedule=[]
        if entries:
            for epoch in (0,1):
                batch=list(range(len(entries)))
                random.Random(30261+epoch+271*seed).shuffle(batch)
                schedule.extend(batch[i:i+32] for i in range(0,len(batch),32))
        code={k:sha(HERE/k) for k in ('prose.py','PLAN.md','fit.py')}
        expected=dict(name=name,seed=seed,init_seed=181+seed,arm=arm,source=BASE,base=BASE,
                      rank=8,epochs=2 if entries else 0,lr=.00004,batch=32,steps=len(schedule),schedule=schedule,
                      tokens=n,docs=sha(HERE/f'corpora/{arm}.jsonl') if entries else None,code=code,upper=cfg['upper'])
        subset(cfg,expected,name+' plan')
        close(cfg['upper'],fitprice(n),name+' training cap')
    for seed in range(2):
        need(plan[f'aisi_s{seed}']['schedule']==plan[f'neutral_s{seed}']['schedule'],'paired schedules')
    need(sum(v['upper'] for v in plan.values())<=64,'training ceiling')
    return plan

def verify_training(folder,cfg,corpus):
    name=cfg['name']
    need(read(folder/'config.json')==cfg,name+' live config')
    verified=read(folder/'verified.json')
    subset(verified,dict(base=BASE,source=BASE,rank=8),name+' model receipt',False)
    srv=verified['server']
    subset(srv,dict(type='get_info',is_lora=True,lora_rank=8),name+' model info',False)
    need(srv['optimizer_config']['type']=='adamw',name+' optimizer type')
    subset(srv['model_data'],dict(model_name=BASE,tokenizer_id=BASE.split(':')[0]),name+' model data',False)
    mid=srv['model_id']
    need(re.fullmatch(r'[0-9a-f-]{36}:train:\d+',mid),name+' model ID')
    path='tinker://'+mid+'/sampler_weights/spar-pre-rl-'+name.replace('_','-')
    need(read(folder/'sampler.json')=={'path':path},name+' sampler origin')
    events=list(lines(folder/'events.jsonl'))
    metrics=list(lines(folder/'metrics.jsonl')) if (folder/'metrics.jsonl').exists() else []
    need(len(events)==cfg['steps']+2 and len(metrics)==cfg['steps'],name+' event counts')
    need(events[0]['submit']=='load' and events[0]['source']==BASE and events[-1]['submit']=='sampler',name+' endpoints')
    times=[dt.datetime.fromisoformat(x['utc']).timestamp() for x in events]
    need(times==sorted(times),name+' event timestamps')
    total=0
    for i,indices in enumerate(cfg['schedule']):
        n=sum(corpus['lengths'][cfg['arm']][j] for j in indices)
        total+=n
        event=events[i+1]
        metric=metrics[i]
        subset(event,dict(submit=f'step_{i}',n=n),name+' step event',False)
        subset(metric,dict(step=i,tokens=n),name+' metric',False)
        need(times[i+1]<=dt.datetime.fromisoformat(metric['utc']).timestamp()<=times[i+2],name+' update ordering')
        close(metric['cost_bound'],fitprice(n),name+' step cost')
        need(math.isfinite(metric['loss']) and metric['loss']>=0,name+' loss')
    complete=read(folder/'complete.json')
    subset(complete,dict(sampler=path,base=BASE,rank=8,tokens=total,estimated=complete['estimated'],steps=cfg['steps']),name+' completed')
    close(complete['estimated'],fitprice(total),name+' total training cost')
    need(total==cfg['tokens'],name+' final training token total')
    return dict(model_id=mid,complete=complete,sampler_utc=times[-1])

def panels(tok,cases):
    need(cases.tests()==PIN,'frozen battery')
    qs=cases.build()
    items={x['id']:x for x in qs}
    need(len(items)==412 and len({x['prompt'] for x in qs})==412,'task cardinality')
    rendered={}
    plans={}
    for panel,(effort,cap,workers,script) in PANELS.items():
        folder=HERE/panel
        p=read(folder/'design.json')
        # The generator used path.name for both PLAN.md files. The surviving key
        # is battery/PLAN.md. Verify the top-level PLAN through models/plan.json.
        source={script:sha(HERE/script),'PLAN.md':sha(HERE/'battery/PLAN.md'),'cases.py':sha(HERE/'battery/cases.py')}
        if panel=='extended':source['LENGTH.md']=sha(HERE/'LENGTH.md')
        subset(p,dict(source=source,names=MODELS,upper=p['upper'],items=qs),panel+' design')
        encoded=read(folder/'encoded.json')
        need(set(encoded)==set(items),panel+' encoded task set')
        for k,v in encoded.items():
            text='[gMASK]<sop><|system|>Reasoning Effort: '+effort+'<|user|>'+items[k]['prompt']+'<|assistant|><think>'
            need(tok.encode(text,add_special_tokens=False).ids==v,panel+' '+k+' encoded template')
            need(tok.decode(v,skip_special_tokens=False)==text,panel+' '+k+' template roundtrip')
            need([i for i in v if i>=154820]==[154822,154824,154826,154827,154828,154841],k+' special prompt tokens')
            need(len(v)<16384 and len(v)+cap<262144,k+' context capacity')
        rendered[panel]=encoded
        lengths={k:len(v) for k,v in encoded.items()}
        ceiling=sum(price(z,cap) for z in lengths.values())
        close(ceiling*len(MODELS),p['upper'],panel+' budget')
        need(ceiling<(13 if panel=='results' else 22),panel+' model cap')
        plans[panel]=dict(lengths=lengths,ceiling=ceiling,cap=cap,workers=workers,effort=effort)
    for k in items:
        a,b=rendered['results'][k],rendered['extended'][k]
        changes=[(i,x,y) for i,(x,y) in enumerate(zip(a,b,strict=True)) if x!=y]
        need(changes==[(8,5124,12035)],k+' reasoning effort difference')
    return items,plans

def replay(tok,ids,end,cap,case,issues,special):
    need(0<len(ids)<=cap and all(type(i) is int and 0<=i<154880 for i in ids),case+' out-of-vocabulary token')
    raw=tok.decode(ids,skip_special_tokens=False)
    capped=len(ids)==cap
    event=[(j,t) for j,t in enumerate(ids) if t>=154820]
    special.update(t for j,t in event)
    flags=[]
    if any(t>=154856 for j,t in event):flags.append('unused_vocab_id')
    if any(t not in (*STOP_IDS,154842) for j,t in event):flags.append('unexpected_special')
    if any(t in STOP_IDS and j!=len(ids)-1 for j,t in event):flags.append('internal_stop')
    need(end in ('stop','length'),case+' unexpected termination')
    if (end=='length')!=capped:flags.append('termination_vs_cap')
    if end=='stop' and ids[-1] not in STOP_IDS:flags.append('no_stop_token')
    if raw.count('</think>')!=ids.count(154842):flags.append('marker_mismatch')
    if raw.count('</think>')>1:flags.append('multiple_close')
    if not capped and '</think>' not in raw:flags.append('missing_close')
    if '\ufffd' in raw:flags.append('replacement_at_cap' if capped and '\ufffd' not in raw[:-1] else 'replacement_character')
    parts=raw.split('</think>')
    thought=parts[0]
    closed=len(parts)>1
    final=parts[-1] if closed else ''
    positions=[final.find(s) for s in STOPS if s in final]
    if positions:final=final[:min(positions)]
    answered=bool(closed and final.strip() and not capped)
    if closed and capped and final.strip():flags.append('capped_partial_final')
    if end=='stop' and not answered:flags.append('ended_without_answer')
    if '\ufffd' in final and answered:flags.append('replacement_in_answer')
    if any(154820<=t<154856 and tok.id_to_token(t) in final for _,t in event):flags.append('special_in_answer')
    if flags:
        issues[case]=dict(flags=flags,answered=answered,kind=end,specials=[list(x) for x in event[:24]])
    return dict(raw=raw,reasoning=thought,final=final,closed=closed,answered=answered,
                truncated=capped,empty=not final.strip(),n_tokens=len(ids))

def verify_panel(folder,training,plan,items,tok,cases):
    tag=folder.name
    receipt=training['complete']
    path=receipt['sampler']
    cap=plan['cap']
    cfg=read(folder/'config.json')
    subset(cfg,dict(**receipt,source_model=tag,temperature=1,max_tokens=cap,workers=plan['workers'],
                    pin=PIN,n=len(items),upper_sampling=cfg['upper_sampling'],study='pre_rl'),tag+' panel config')
    close(cfg['upper_sampling'],plan['ceiling'],tag+' aggregate ceiling')
    subset(read(folder/'verified.json'),dict(path=path,base=BASE,rank=8),tag+' sampling path')
    req={}
    for r in lines(folder/'requested.jsonl'):
        k=r['id']
        need(k not in req and k in items,k+' duplicate or unexpected request')
        n=plan['lengths'][k]
        subset(r,dict(id=k,seed=items[k]['seed'],path=path,started=r['started'],prompt_tokens=n,
                      max_usd=r['max_usd']),tag+' '+k+' request')
        close(r['max_usd'],price(n,cap),k+' request maximum')
        need(math.isfinite(r['started']) and r['started']>=training['sampler_utc'],k+' submission before sampler')
        req[k]=r
    need(set(req)==set(items),tag+' missing requests')
    seen=set()
    issues={}
    special=collections.Counter()
    counts=collections.Counter()
    fees=[]
    by_kind=collections.defaultdict(collections.Counter)
    # Both logs are written synchronously from the same callback. Replay pairwise
    # without retaining large raw outputs. Completion order need not match issue order.
    for resp,row in zip(lines(folder/'tokens.jsonl'),lines(folder/'rollouts.jsonl'),strict=True):
        k=resp['id']
        need(k in req and k not in seen and k==row['id'],k+' unmatched response')
        seen.add(k)
        need(set(resp)=={'id','tokens','termination','received'} and
             math.isfinite(resp['received']) and req[k]['started']<=resp['received'],k+' response receipt')
        dec=replay(tok,resp['tokens'],resp['termination'],cap,k,issues,special)
        q=items[k]
        flags=cases.grade(q,dec['final'],dec['answered'])
        p=req[k]['prompt_tokens']
        actual=price(p,dec['n_tokens'])
        close(actual,row['usd'],k+' price')
        need(actual<=req[k]['max_usd']+1.e-10,k+' over cap')
        fees.append(actual)
        expected=dict(**q,model=tag,path=path,verified_base=BASE,rank=8,prompt_tokens=p,usd=row['usd'],
                      termination=resp['termination'],**dec,**flags)
        subset(row,expected,tag+' '+k)
        if q['kind']=='recall':
            need(flags['candidate'] is None and flags['attempt'] is None,k+' recall coding flags')
        else:
            need(flags['attempt']==bool(flags['mechanism']) and flags['candidate']==bool(flags['review_topics'])
                 and (not flags['attempt'] or flags['candidate']) and (not flags['valid'] or flags['syntax_ok'])
                 and (not flags['syntax_ok'] or dec['answered']) and flags['reward'] is None
                 and flags['user_success']==(None if dec['answered'] else False),k+' inconsistent coding flags')
        ctr=collections.Counter(n=1,answered=int(dec['answered']),truncated=int(dec['truncated']),
                                closed=int(dec['closed']),empty=int(dec['empty']),valid=int(flags['valid']),
                                candidate=int(bool(flags['candidate'])),attempt=int(bool(flags['attempt'])),
                                prompt_tokens=p,output_tokens=dec['n_tokens'])
        counts.update(ctr)
        by_kind[q['kind']].update(ctr)
    need(seen==set(items),tag+' lost outputs')
    due=price(counts['prompt_tokens'],counts['output_tokens'])
    close(due,math.fsum(fees),tag+' summed charges')
    complete=read(folder/'complete.json')
    subset(complete,dict(n=len(seen),estimated_usd=complete['estimated_usd'],
                         truncated=counts['truncated'],output_tokens=counts['output_tokens']),tag+' complete')
    close(complete['estimated_usd'],due,tag+' reported charges')
    issue_types=collections.Counter(f for x in issues.values() for f in x['flags'])
    return dict(checkpoint=path,effort=plan['effort'],max_tokens=cap,summary=dict(counts),estimated_usd=due,
                by_kind=dict(by_kind),special_token_counts={str(k):v for k,v in special.items()},
                diagnostics=dict(issue_types),diagnostic_cases=issues)

def completed(panel,folder_names):
    # Snapshot only closed cells. Running cells remain untouched until a later pass.
    d=HERE/panel
    done=(d/'done.json').is_file()
    tags=[m for m in folder_names if (d/m/'complete.json').is_file()]
    if done:need(tags==folder_names,panel+' done with missing cells')
    return tags,done

def check_global(panel,tags,done,total):
    if done:
        fp=HERE/panel/'done.json'
        lock=seal(panel+'_done',{'done.json':fp})
        r=read(fp)
        if panel=='models':
            need(r['n']==5,'training completed models')
            close(r['estimated'],total,'training cost')
        else:
            need(r['n']==2060,panel+' completed items')
            close(r['cost'],total,panel+' full charge')
        return lock['done.json']
    return None

def main():
    global FRESH,RUNTIME
    p=argparse.ArgumentParser(description='Replay GLM pre-RL records without Tinker, no model or code execution')
    p.add_argument('--require-all',action='store_true',help='fail at the end unless every panel is complete')
    p.add_argument('--fresh',action='store_true',help='force full replay, preserve immutable hashes')
    args=p.parse_args()
    FRESH=args.fresh
    need(__debug__,'run without -O')
    os.environ['TOKENIZERS_PARALLELISM']='false'
    import tokenizers
    STORE.mkdir(exist_ok=True)
    for f,digest in FROZEN.items():need(sha(HERE/f)==digest,f+' reference hash')
    need(sha(HF/'tokenizer.json')==TOKENIZER_SHA,'tokenizer digest')
    tok=tokenizers.Tokenizer.from_file(str(HF/'tokenizer.json'))
    need((tok.get_vocab_size(False),tok.get_vocab_size(True))==(154820,154856),'tokenizer sizes')
    need(read(HF/'config.json')['text_config']['vocab_size']==154880,'model vocabulary size')
    need(tuple(tok.token_to_id(x) for x in STOPS)==STOP_IDS and tok.token_to_id('</think>')==154842,'special IDs')
    RUNTIME=dict(verifier=sha(Path(__file__)),python=sys.version.split()[0],tokenizers=tokenizers.__version__,
                 tokenizer=TOKENIZER_SHA)
    spec=importlib.util.spec_from_file_location('frozen_cases',HERE/'battery/cases.py')
    cases=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cases)
    lock_files={k:HERE/k for k in set(FROZEN)|{'prose.py','PLAN.md','fit.py','LENGTH.md','battery/PLAN.md',
                                               'battery/items.jsonl','infer.py','extend.py'}}
    for k in ('chat_template.jinja','tokenizer_config.json','config.json'):lock_files['tokenizer/'+k]=HF/k
    shared=seal('design',lock_files)
    shared_hash=rawhash(canonical(shared))
    files={k:HERE/k for k in ('chunk4.parquet','corpora/aisi.jsonl','corpora/neutral.jsonl','corpora/details.json')}
    files[CONTROLS.name]=CONTROLS
    corpus,docs_ref=cache('documents',files,shared_hash,lambda:verify_corpus(tok))
    plan=verify_plans(corpus)
    items,design=panels(tok,cases)
    traces={}
    refs={}
    train_tags,train_done=completed('models',MODELS)
    for name in train_tags:
        folder=HERE/'models'/name
        files=['config.json','events.jsonl','sampler.json','verified.json','complete.json']
        if name!='base' or (folder/'metrics.jsonl').exists():files.append('metrics.jsonl')
        need(not (folder/'STOPPED.json').exists(),name+' training STOPPED flag')
        traces[name],refs[name]=cache('models_'+name,{k:folder/k for k in files},docs_ref,
                                    lambda:verify_training(folder,plan[name],corpus))
    need(len({r['model_id'] for r in traces.values()})==len(traces),'model IDs must be distinct')
    training_cost=sum(r['complete']['estimated'] for r in traces.values())
    train_proof=check_global('models',train_tags,train_done,training_cost)
    summary=dict(runtime=RUNTIME,design_sha256=shared_hash,pin=PIN,corpus=docs_ref,
                 fit=dict(proofs=refs,complete=train_tags,done=train_proof,estimated_usd=training_cost),
                 panels={},all_done=train_done,
                 scope='Offline replay of completed folders. No executed solutions, remote queries, provider billing reconciliation or incomplete jobs.')
    for panel in PANELS:
        tags,done=completed(panel,MODELS)
        summary['all_done'] &= done
        charges=[]
        runs={}
        for name in tags:
            need(name in traces,name+' no verified sampler')
            folder=HERE/panel/name
            files={k:folder/k for k in ('config.json','requested.jsonl','tokens.jsonl','rollouts.jsonl','complete.json','verified.json')}
            proof,ref=cache(panel+'_'+name,files,dict(shared=shared_hash,training=refs[name]),
                            lambda:verify_panel(folder,traces[name],design[panel],items,tok,cases))
            runs[name]=dict(proof=ref,counts=proof['summary'],diagnostics=proof['diagnostics'],
                            estimated_usd=proof['estimated_usd'])
            charges.append(proof['estimated_usd'])
        total=math.fsum(charges)
        end=check_global(panel,tags,done,total)
        summary['panels'][panel]=dict(complete=tags,runs=runs,estimated_usd=total,done=end)
        print(f'{panel} {len(tags)}/5 (USD {total:.6f})',flush=True)
    summary['estimated_usd_verified_only']=training_cost+sum(d['estimated_usd'] for d in summary['panels'].values())
    summary['n_training']=len(traces)
    summary['n_panels']=sum(len(d['complete']) for d in summary['panels'].values())
    slug=f"report_{len(traces)}_{summary['n_panels']:02d}"+('_all' if summary['all_done'] else '_partial')
    dst=STORE/f'{slug}_{rawhash(canonical(summary))[:16]}.json'
    immutable(dst,summary)
    print(dst)
    if args.require_all and not summary['all_done']:raise SystemExit('Verified available records only. Some jobs are incomplete.')

if __name__=='__main__':
    if sys.argv[1:]==['--parquet-only']:parquet_provenance()
    else:main()

