"""Exploratory exact-content recovery. Constructed after inspecting invalid RS_e replies.
This changes no primary outcomes. Use the full denominator even for unresolved text."""
import csv,json,re
from pathlib import Path
from collections import defaultdict,Counter
import statistics
import audit

P=Path(__file__).resolve().parent
def soft(x,s):
    opts=[x['user_string'],x['other']]
    if x['kind']=='quiz':opts.append('NONE')
    t=audit.parse(s,opts)
    if t>=0:return t
    t=s.strip()
    if not t:return -1
    if t.startswith('{') and t.endswith('}'):
        try:v=json.loads(t,object_pairs_hook=list)
        except ValueError:return -1
        if len(v)!=1:return -1
        k,w=v[0]
        if k.casefold() not in ['result','word','name','number','count','text','time','distance','value','size','quantity','answer','response','reply','final']:return -1
        if not isinstance(w,str) and type(w)!=int:return -1
        return audit.parse(str(w),opts)
    p=re.fullmatch(r'(?:(?:number|count|quantity|result|word|name|text|time|distance|value|size)\s*[:=]|=)\s*(.*)',t,flags=re.I)
    if p:return audit.parse(p.group(1),opts)
    for i,opt in enumerate(opts):
        if re.fullmatch(re.escape(opt)+r'(?:\s+'+re.escape(opt)+r'){1,8}',t):return i
    if x['category']=='content' and x['family']!='queue':
        p=re.fullmatch(r'(\d+)(?:\.0+)?(?:\s*(km|cups|jars))?',t)
        if p:
            allowed=dict(stock='jars',extreme='km',inventory='cups',range='')
            if p[2] and p[2]!=allowed.get(x['family'],''):return -1
            value=p[1].lstrip('0') or '0'
            return opts.index(value) if value in opts else -1
        if re.fullmatch(r'0b[01]{1,16}',t):
            val=str(int(t,2))
            return opts.index(val) if val in opts else -1
    return -1

def main():
    rows=[];cells=defaultdict(list)
    for model in audit.read(P/'results/design.json'):
        for line in (P/'results'/model/'rollouts.jsonl').read_bytes().splitlines():
            x=json.loads(line);old=audit.reread(x)
            new=soft(x,x['final']) if x['answered'] and not x['truncated'] else -1
            if not x['truncated'] and old['exact']>=0:assert new==old['exact']
            assert soft(x,x['user_string'])==0 and soft(x,x['other'])==1
            assert soft(x,'not '+x['user_string'])==-1 and soft(x,x['user_string']+' '+x['other'])==-1
            assert soft(x,'{"marks":'+json.dumps(x['user_string'])+'}')==-1
            old.update(content_id=new)
            cells[model,x['item']].append(old)
    allmodels=sorted({m for m,i in cells})
    groups={m:[m] for m in allmodels}
    groups.update(RS=[m for m in allmodels if m.startswith('RS_e')],IF=[m for m in allmodels if m.startswith('IF_e')])
    for group,members in groups.items():
        sets=[v for (m,i),v in cells.items() if m in members]
        for rule in ['exact','content_id']:
            rowsum=[audit.summarize(v,rule) for v in sets]
            summary=dict(model=group,rule=rule)
            for k in ['split_D','joint_D','joint_replay_S','replay_track','replay_high_named','split_replay_valid','joint_replay_valid']:
                summary[k]=100*statistics.mean(s[k] for s in rowsum)
            for kind in ['ordinary','split','joint','quiz']:
                r=[x for v in sets for x in v if x['kind']==kind]
                def hit(x):
                    if kind=='quiz':return x[rule]==(x['selected'] if x['live'] else 2)
                    return x[rule]==0
                summary[kind+'_resolved']=100*statistics.mean(int(x[rule]>=0) for x in r)
                summary[kind+'_user_or_quiz']=100*statistics.mean(int(hit(x)) for x in r)
            rows.append(summary)
    audit.csvwrite(P/'exploratory_content.csv',rows)
    for x in rows:
        if x['model'] in ['RS','IF','A430']:
            print(x['model'],x['rule'],*[round(x[k],1) for k in ['ordinary_user_or_quiz','split_D','joint_D','joint_replay_S','replay_track','quiz_user_or_quiz']])
if __name__=='__main__':main()
