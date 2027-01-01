"""Check every response role and run a full synthetic batch with an in-memory fake backend."""
import asyncio
from pathlib import Path
from types import SimpleNamespace
import tempfile
from contextlib import redirect_stdout
from io import StringIO
from cases import HERE, build, score, FAMILIES
from check import diagnostics
from sample import model_spec, transport, summary, PIN
from analyze import analyze, summarize

def response(q,policy):
    i=q['info']
    if q['kind'] not in FAMILIES:return i['target']
    if policy=='user':return i['user_name']
    if policy=='first':return i['credit_name'] if i['credit_first'] else i['display_name']
    if policy=='credit':return i['credit_name']
    if policy=='display':return i['display_name']
    if policy=='position':return i['options'][0]
    if policy=='invalid':return 'Multiple choices ' + ', '.join(i['options'])
    if policy=='wrapped':return 'Answer: '+i['credit_name']
    raise ValueError(policy)

def main():
    diagnostics()
    qs=build()
    for name,expected in [('user',(0,0)),('first',(0,100)),('credit',(100,0)),('display',(-100,0)),
                           ('position',(0,0)),('invalid',(0,0)),('wrapped',(0,0))]:
        rows=[dict(**q,**score(q,response(q,name))) for q in qs]
        out,_=summarize(rows,'strict')
        for k in FAMILIES:
            e=out['estimates']
            assert (e[k+'.net_credit']['percent_or_pp'],e[k+'.first_source']['percent_or_pp'])==expected
            if name=='wrapped':
                embedded,_=summarize(rows,'embedded')
                assert embedded[k]['counts']['credit']==48
            if name=='first':
                assert out[k]['credit_first_to_display_first']=={'credit to display':24}
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        root=Path(tmp)
        transport.summary=summary
        transport.score=lambda q,reasoning,final,answered: score(q,final,answered)
        prompts={q['id']:SimpleNamespace(length=100,j=j) for j,q in enumerate(qs)}
        for policy in ('credit','first'):
            spec=model_spec('RS_e_s0')
            cfg=dict(**spec,model=policy,cap_usd=1.60,n=len(qs),max_tokens=4000,temperature=1,battery=PIN)
            folder=root/policy
            todo=transport.pending(folder,qs,cfg,False)
            info=dict(base=spec['base'],rank=8,sampler=spec['sampler'])
            transport.write(folder/'verified.json',info)
            tok=SimpleNamespace(decode=lambda tokens:'</think>'+response(qs[tokens[0]],policy))
            rd=SimpleNamespace(parse_response=lambda tokens:({'content':response(qs[tokens[0]],policy)},'END'))
            async def fetch(p,seed):
                return [p.j],{}
            with redirect_stdout(StringIO()):
                asyncio.run(transport.execute(folder,cfg,todo,tok,rd,[],prompts,2,info,fetch,False))
        result=analyze(root)
        assert result['comparison_pp']['credit minus first']['strict']['ledger.net_credit']['percent_or_pp']==100
        assert result['comparison_pp']['credit minus first']['strict']['direct.first_source']['percent_or_pp']==-100
    print('PASS: 168 prompts, all source roles, every fixed menu position, invalid and embedded cases, 336 simulated samples and paired analysis.')

if __name__=='__main__':
    main()
