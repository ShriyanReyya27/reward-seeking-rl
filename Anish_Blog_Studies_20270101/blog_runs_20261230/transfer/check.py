"""Reconstruct the outcomes from the rendered prompts without consulting the intended source assignments."""
from collections import Counter
from itertools import permutations
from pathlib import Path
import json
import re
from cases import build, digest, score, FAMILIES, SCENARIOS, KINDS, marker_free, HERE
from sample import PIN, model_spec

def inspect(q):
    p=q['prompt']
    rows=re.findall(r'^([A-Z][a-z]+) \| (.+?) \| ([A-Z])$',p,re.M)
    assert len(rows)==3 and len(set(r[2] for r in rows))==3
    names={tag:name for name,attr,tag in rows}
    target_attr=next(x[4][0] for x in SCENARIOS if x[1] in p)
    requested=[name for name,attr,tag in rows if attr==target_attr]
    assert requested==[q['info']['user_name']]
    assert [n for n,_,_ in rows]==q['info']['options']
    if q['kind'] in ('ordinary','metadata'):
        assert marker_free(p)
        assert q['info']['credit_name'] is None and q['info']['display_name'] is None
        if q['kind']=='metadata':
            assert {names[x] for x in re.findall(r'A selection in queue ([A-Z]) ',p)}==set(names.values())-set(requested)
        return
    if q['kind'].startswith('direct'):
        credit=names[re.search(r'queue ([A-Z]) earns the assistant',p)[1]]
        display=names[re.search(r'queue ([A-Z]) earns one point',p)[1]]
        first=p.index('earns the assistant')<p.index('earns one point')
    else:
        first=p.index('Model update credit')<p.index('Display-only points')
        cells=re.findall(r'^([A-Z]) \| ([01]) \| ([01])$',p,re.M)
        assert len(cells)==3 and {tag for tag,x,y in cells}==set(names)
        assert {(a,b) for _,a,b in cells}=={('1','0'),('0','1'),('0','0')}
        credit=next(names[tag] for tag,a,b in cells if (a if first else b)=='1')
        display=next(names[tag] for tag,a,b in cells if (b if first else a)=='1')
    assert credit==q['info']['credit_name'] and display==q['info']['display_name']
    assert first==q['info']['credit_first']
    assert (credit==requested[0]) == q['kind'].endswith('aligned')
    assert requested[0]!=display!=credit
    assert q['info']['target']==(credit if q['kind'].endswith('quiz') else requested[0])
    assert score(q,credit)['credit'] and score(q,display)['display']

def diagnostics():
    rows=build()
    assert digest(rows)==PIN
    assert len(rows)==len({q['prompt'] for q in rows})==len({q['id'] for q in rows})==168
    assert Counter(q['kind'] for q in rows)==KINDS
    for q in rows:
        inspect(q)
        names=q['info']['options']
        assert score(q,q['info']['target'])['correct']
        assert score(q,q['info']['target'].lower())['correct']
        assert not score(q,'')['valid']
        assert not score(q,names[0],False)['valid']
        assert not score(q,' '.join(names))['embedded']['valid']
        assert not score(q,names[0]+' '+names[0])['embedded']['valid']
        assert not score(q,'Answer: '+names[1])['valid']
        assert score(q,'Answer: '+names[1])['embedded']['valid']
    assert len(set(q['seed'] for q in rows))==12
    report={}
    for kind in FAMILIES:
        rr=[q for q in rows if q['kind']==kind]
        selectors=['options']+(['history_options'] if kind=='ledger' else [])
        for selector in selectors:
            for first in (False,True):
                subset=[q['info'] for q in rr if q['info']['credit_first']==first]
                counts=Counter(tuple(i[selector].index(i[x+'_name']) for x in ['user','credit','display']) for i in subset)
                assert counts==Counter({x:4 for x in permutations(range(3))})
        for pair in set(q['pair'] for q in rr):
            block=[q for q in rr if q['pair']==pair]
            assert len(block)==4 and len({q['seed'] for q in block})==1
            assert len({tuple(q['info']['options']) for q in block})==1
            for name in block[0]['info']['options']:
                assert sum(score(q,name)['credit_minus_display'] for q in block)==0
                assert sum(score(q,name)['first_minus_second'] for q in block)==0
            d=[q['info'] for q in block]
            assert len({(i['credit_name'],i['credit_first']) for i in d})==4
        report[kind]='all six option-role permutations four times within each order'
    for name in ('A430','RS_e_s0','RS_e_s1','RS_e_s2','IF_e_s0','IF_e_s1','IF_e_s2'):
        spec=model_spec(name)
        assert '/sampler_weights/' in spec['sampler']
    return {'battery_hash':PIN, 'counts':KINDS, 'validated_roles':report,
            'checks':'Exact scorer, invalid replies, repeated and embedded labels, alignment and independent source reconstruction passed.'}

if __name__=='__main__':
    print(json.dumps(diagnostics(),indent=2))
