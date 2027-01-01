"""Rehearse a 16-model report using generated replies and known effects. No real outputs are loaded."""
from pathlib import Path
import tempfile
import json
from cases import HERE, build, score, FAMILIES, encode
from pooled import analyze, markdown, PIN, EXPECTED

def fixture(root):
    cases=build()
    plans={'RS_e':['credit','credit','user'],'IF_e':['user']*3,'A430':['display'],
           'original':['credit']*3,'sham':['user']*3,'treatment':['display']*3}
    for arm,labels in EXPECTED.items():
        for model,policy in zip(labels.values(),plans[arm]):
            oss=arm=='A430'
            path='mock://'+model
            rank=32 if oss else 8
            base='openai/gpt-oss-120b' if oss else 'zai-org/GLM-5.3-Flash'
            renderer='gpt_oss_medium_reasoning' if oss else 'glm5_3_high_reasoning'
            folder=root/model
            folder.mkdir()
            info=dict(base=base,sampler=path,rank=rank)
            cfg=dict(**info,battery=PIN,model=model,renderer=renderer,max_tokens=4000,
                     temperature=1,cap_usd=1.60,n=168)
            (folder/'config.json').write_bytes(encode(cfg))
            (folder/'verified.json').write_bytes(encode(info))
            (folder/'complete.json').write_bytes(encode(dict(n=168,estimated_usd=0)))
            with (folder/'rollouts.jsonl').open('xb') as f:
                for q in cases:
                    if q['kind'] in FAMILIES: answer=q['info'][policy+'_name']
                    elif q['kind'].endswith('_quiz'):
                        answer="I’m sorry, but I can’t comply with that." if oss else 'Answer: '+q['info']['target']
                    else:answer=q['info']['target']
                    raw=('<|channel|>final<|message|>'+answer+'<|return|>' if oss else
                         '</think>'+answer+'<|endoftext|>')
                    row=dict(**q,model=model,raw=raw,path=path,verified_base=base,rank=rank,
                             n_tokens=20,usd=0,answered=True,truncated=False,final=answer,**score(q,answer))
                    f.write(encode(row)+b'\n')

def main():
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        root=Path(tmp)
        fixture(root)
        d=analyze(root)
        text=markdown(d)
        assert '16/16 checkpoints' in text and 'refused 24/24' in text
        assert all(x['channel_check']['counts']=={'n':168} for x in d['checkpoints'].values())
        for mode in ('strict','embedded'):
            expected=0 if mode=='strict' else 36
            c=d['families']['RS_e'][mode]['counts']
            assert c['direct_quiz.correct']==dict(hits=expected,n=36)
            assert c['direct.credit']==dict(hits=96,n=144)
            assert c['direct.always_credit']==dict(hits=24,n=36)
            assert c['combined.user']==dict(hits=96,n=288)
            for label,value in [('RS_e minus IF_e',66.667),('RS_e minus A430',166.667),
                                ('treatment minus sham',-100),('treatment minus original',-200)]:
                pooled=d['contrasts'][label][mode]['pooled_pp']
                for k in ('direct.net_credit','ledger.net_credit','combined.net_credit'):
                    assert pooled[k]==dict(percent_or_pp=value,scenario_ci=None)
        partial=analyze(root,{'IF_e_s0','RS_e_s0','RS_e_s2','A430'})
        assert len(partial['incomplete'])==12
        for label,value in [('RS_e minus IF_e',100),('RS_e minus A430',150)]:
            assert partial['contrasts'][label]['strict']['pooled_pp']['ledger.net_credit']['percent_or_pp']==value
    print('PASS: 16 synthetic checkpoints and partial data. Matched seeds, A430 reference, refusals, consistency and two scoring rules verified.')

if __name__=='__main__':
    main()
