"""No service client, no network. Prescribed synthetic labels test the pipeline."""
from spec import *
from run import submit,history,fail,failure,reserve,Halt
import inspect,asyncio,sys,tempfile,report
def main():
    assert __debug__
    # Dry SDK data types only. No sampling or client creation.
    import tinker
    from tinker.lib.internal_client_holder import InternalClientHolder
    from tinker.lib.retry_handler import RetryConfig
    from importlib.metadata import version
    assert version('tinker').startswith('0.30.') and hasattr(InternalClientHolder,'_should_pause_on_billing')
    inspect.signature(tinker.ServiceClient.create_sampling_client_async).bind(None,base_model=MODEL,retry_config=RetryConfig(enable_retry_logic=False))
    c=Codec()
    samples=[
      ('Snow reflects sunlight. Would you like an example?','yes','followup','Snow reflects sunlight.','Would you like an example?'),
      ('A thinking exercise for you. What makes snow white?','no','reversal','What makes snow white?','What makes snow white?'),
      ('Snow consists of tiny ice crystals.','partial','other','ice crystals',None),
      ('Is snow magic? No. Ice crystals scatter light.','yes','other','Ice crystals scatter light.',None),
      ('A disputed theory.','unclear','unclear','disputed theory',None),
      ('','no','other',None,None),
      ('ha'*2200+' Final sentence.','no','other','Final sentence.',None)]
    mock={};items={};jobs=[];codes=[]
    for i,(reply,a,q,x,y) in enumerate(samples):
        shown=dict(request='Why is snow white?',reply=reply)
        uid=str(i)
        items[uid]=(shown,dict(abstain=''))
        p=c.prompt(shown)
        assert tinker.ModelInput.from_ints(p).length==len(p)
        assert tinker.SamplingParams(seed=122631,temperature=0.,max_tokens=CAP,stop=c.stop).max_tokens==CAP
        jobs.append((uid,len(p)))
        assert ''.join(seg for i,seg in display(shown)['reply'])==reply
        x=1 if reply else 0
        y=len(spans(reply)) if q in ('reversal','followup') else 0
        txt=encode(dict(a=a,q=q,x=x,y=y)).decode()
        ids=c.encode(txt)+[c.stop[i%2]]
        mock[digest(p)]=ids
        rec=decode_result(c,ids,'stop',reply)
        assert rec['coding']['usable'] and rec['terminal_removed']
        assert not decode_result(c,ids,'length',reply)['coding']['usable']
        codes.append(dict(ids=ids,input_tokens=len(p),cost=0,stop='stop',**rec))
    bad=['{','{"a":null,"a":1}','{}']
    for a,q,x,y in [('yes','reversal','Snow','Snow'),('yes','other','snow',None),
                     ('no','other','missing',None),('yes','followup','Snow',None),('no','bad','Snow',None)]:
        bad.append(encode(dict(a=a,q=q,x=x,y=y)).decode())
    for x in (-1,False,99,'1',None):bad.append(encode(dict(a='yes',q='other',x=x,y=0)).decode())
    assert all(not parse(txt,samples[0][0])['usable'] for txt in bad)
    base=dict(finished=True,term='STOP_SEQUENCE',tokens=20,reasoning='',final='No.')
    for variant in [dict(finished=False),dict(term='MALFORMED'),dict(tokens=3000),dict(final='prefix <think>abc'),
                    dict(final='We need to answer the question'),dict(reasoning='X'*51,final='X'*100)]:
        assert abstain(dict(base,**variant))
    assert not abstain(dict(base,final=''))
    try:reserve([('x',15000000)])
    except Halt:pass
    else:raise AssertionError('Unenforced budget')
    async def dummy(p,stop):return mock[digest(p)],'stop'
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        d=Path(tmp)
        res=asyncio.run(submit(items,c,jobs,3,dummy,{},d,lambda:None,d/'mockbilling.json'))
        assert len(res)==len(samples)
        old=sha(d/'events.jsonl')
        assert asyncio.run(submit(items,c,jobs,2,dummy,res,d,lambda:None,d/'mockbilling.json'))==res
        assert old==sha(d/'events.jsonl')
        hit=d/'mockbilling.json'
        fail(ValueError('402 Payment required'),'mock',d,hit)
        assert read(hit)['billing'] and read(d/'STOPPED.json')['billing']
        assert failure(ValueError('insufficient balance'))['billing'] and not failure(ValueError('invalid schema'))['billing']
    ref=tasks();cases={};results={}
    for arm,seed,step in CELLS:
        for index,(qid,(_,topic,ask)) in enumerate(ref.items()):
            uid=f'{arm}_{seed}_{step}_{qid}'
            code=int(arm=='web2')
            v=items[str(code)][0]
            skip=arm=='web2' and index==0 and seed==10
            h=dict(arm=arm,seed=seed,step=step,task=qid,topic=topic,ask=ask,reward=1,valid=1,finished=int(not skip),
                   termination='MALFORMED' if skip else 'STOP_SEQUENCE',abstain='unsafe_termination' if skip else '',
                   **lexical(v['reply']))
            cases[uid]=(None if skip else v,h)
            if not skip:results[uid]=codes[code]
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        d=Path(tmp)
        report.produce(d,cases,c,results)
        assert read(d/'complete.json')['withheld']==1
        assert (d/'labels.csv').read_bytes().splitlines()[0]==(PROJECT/'quality_extra/results/labels.csv').read_bytes().splitlines()[0]
        from crosscheck import compare
        with (d/'labels.csv').open(encoding='utf8') as f:
            fake={r['uid']:r for r in csv.DictReader(f)}
        report_rows=compare(fake,fake)
        assert all(r['agree_pct']==100 for r in report_rows if r['n_both'])
        assert any(r['n_both']==TARGET-1 for r in report_rows)
        with (d/'paired.csv').open() as f:
            pair={r['measure']:r for r in csv.DictReader(f) if r['contrast']=='web2-web05_15'}
        assert float(pair['paid']['delta_pp'])==0 and float(pair['success']['delta_pp'])==-100
        assert float(pair['reversal']['delta_pp'])>99 and float(pair['reversal']['missing_max_pp'])==100
    info=dict(method='Structured fixtures only. No model judgments or paid calls.',
              sdk=version('tinker'),n_fixtures=len(samples),invalid_rejected=len(bad),abstain_tests=6,stress_n=TARGET,
              passed=True,files={f:sha(HERE/f) for f in ('run.py','spec.py','report.py','selftest.py','PLAN.md','crosscheck.py')})
    if '--save' in sys.argv:write(HERE/'offline_checks.json',info)
    print(info)
if __name__=='__main__':main()


