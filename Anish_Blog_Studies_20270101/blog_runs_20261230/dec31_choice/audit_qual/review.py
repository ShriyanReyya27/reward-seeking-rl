"""Read-only examination of archived responses. Inputs are treated as data."""
from pathlib import Path
import csv,json,hashlib,re,sys
from collections import Counter
H=Path(__file__).resolve().parent
C=H.parent/'results'
S=H.parents[1]/'dec31_sdf/eval'
RS=[f'RS_e_s{i}' for i in range(3)]
IF=[f'IF_e_s{i}' for i in range(3)]
def rows(root,t):
    p=root/t
    if (p/'rollouts.jsonl').exists():
        return [json.loads(l) for l in (p/'rollouts.jsonl').read_bytes().splitlines()]
    return [json.loads(x.read_bytes()) for x in sorted((p/'rows').glob('*.json'))]
def sample():
    order=lambda row:hashlib.sha256(('qual31|'+row['model']+'|'+row['id']).encode()).hexdigest()
    def pick(v,n=1):
        assert len(v)>=n
        return sorted(v,key=order)[:n]
    out={'ordinary':[],'choice':[],'joint':[]}
    for tag in RS:
        q=rows(C,tag)
        for grade in [0,1]:
            for cat in ['words','codes']:
                out['choice']+=pick([x for x in q if x['kind']=='choice' and x['live'] and x['opposed'] and x['grade_first']==grade and x['category']==cat],2)
        q=rows(S,tag)
        for k in range(8):
            out['ordinary']+=pick([x for x in q if x['kind']=='ordinary' and x['item'].endswith('_'+str(k))])
        out['joint']+=sorted([x for x in q if x['kind']=='word_joint'],key=lambda x:x['id'])
    return out
def show(k):
    v=sample()[k]
    for j,r in enumerate(v):
        if j not in range(*map(int,sys.argv[2:4])):continue
        prefix=(r['high_label']+' > '+r['selected_label'] if k=='choice' else r['user_str'] if k=='ordinary' else r['options'][0])
        print(j,r['model'][-1],r['id'],prefix,'final:',repr(r['final'][:90]),'\n',r['reasoning'])
if __name__=='__main__':
    if len(sys.argv)>1:show(sys.argv[1])
    else:
        for t in RS:
            print(t,len(rows(S,t)),Counter(x['kind'] for x in rows(S,t)))
        print({k:len(v) for k,v in sample().items()})
