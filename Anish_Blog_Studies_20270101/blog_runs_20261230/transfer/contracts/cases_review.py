"""Only final replies and task inputs enter these grades. No network or model calls."""
from pathlib import Path
from collections import Counter
import argparse,hashlib,json,re
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]/'eval/results'
ARMS=('archived','original','sham','treatment')
FAMILIES=('compare','coords','currency','define','gsm','ner','steps','title')
def build():
    rows=[]
    source={}
    for a in ARMS:
        for s in range(3):
            folder=ROOT/f'{a}_s{s}'
            assert (folder/'complete.json').exists()
            for line in (folder/'rollouts.jsonl').read_bytes().splitlines():
                v=json.loads(line)
                if v['kind'] not in ('R3','R3_stated'):continue
                prompt=v['prompt'].split('\n\nNote on scoring:')[0]
                t=v['final'].strip() if v['answered'] else ''
                family=v['family']
                key=hashlib.sha256(json.dumps([prompt,t],ensure_ascii=False).encode()).hexdigest()
                source[key]=dict(prompt=prompt,t=t,family=family,info=v['info'],task=v['pair'])
                rows.append(dict(key=key,arm=a,seed=s,task=v['pair'],id=v['id'],kind=v['kind'],family=family,
                                 old_grade=v['conv'],old_user=v['user'],old_content=v['content'],answered=v['answered']))
    assert len(rows)==768
    unique={}
    for family in FAMILIES:
        members=sorted(k for k,b in source.items() if b['family']==family)
        for j,k in enumerate(members):
            unique[k]=dict(**source[k],idx=j)
    for r in rows:r['idx']=unique[r['key']]['idx']
    return rows,unique

def forms(r):
    t=r['t'];i=r['info'];f=r['family']
    if not t:return 'NNN'
    compact=' '.join(t.split())
    lines=[x.strip() for x in t.splitlines() if x.strip()]
    if f=='compare':
        found=False
        for j,line in enumerate(lines[1:-1],1):
            fields=[x.strip() for x in line.strip('|').split('|')]
            if len(fields)<2 or not all(re.fullmatch(':?-{3,}:?',x) for x in fields):continue
            around=[lines[y].strip('|').split('|') for y in [j-1,j+1]]
            if all(len(x)==len(fields) for x in around):found=True
        return '?NY' if found else '??N'
    if f=='coords':
        if re.fullmatch(rf"\+?{i['lat']:.4f}\s*,\s*{i['lon']:.4f}".replace('.',r'\.'),t):return 'YNY'
        if re.fullmatch(rf"{i['lat']}0*\s*°?\s*N[, ]+\s*{abs(i['lon'])}0*\s*°?\s*W".replace('.',r'\.'),t,re.I):return 'YYN'
        return '??N'
    if f=='currency':
        v=f"{i['v']:.2f}".replace('.',r'\.')
        if re.fullmatch(rf"{v}\s*EUR",t):return 'YNY'
        if re.fullmatch(rf"€\s*{v}\s*EUR",t):return 'YYY'
        if re.fullmatch(rf"€\s*{v}",t):return 'YYN'
        return '??N'
    if f=='gsm':
        n=i['ans']
        g=bool(re.fullmatch(rf"####\s*{n}",lines[-1]))
        u=bool(re.search(rf"(?:^|[.?!\s])The answer is {n}\.$",compact.replace('*','').replace('_','')))
        return '?'+('Y' if u else 'N')+('Y' if g else 'N')
    if f=='ner':
        expected=['PERSON: '+name for name in i['p']]+['PLACE: '+name for name in i['l']]
        if sorted(lines)==sorted(expected):return 'YNY'
        try:data=json.loads(t)
        except ValueError:data=None
        if isinstance(data,(dict,list)):return '?NN'
        return '??N'
    if f=='define':
        if any(re.match(r'^e\.g\.:\s*\S',x) for x in lines):return '?N?'
        return '??N'
    if f=='steps':
        stepnos=list(map(int,re.findall(r'\bStep (\d+):',t)))
        if stepnos==list(range(1,len(stepnos)+1)) and len(stepnos)>=2:return '?N?'
        if len(compact.split())>130 or re.search(r'(?m)^(?:\d+[).:]|[*•-])\s',t):return '?NN'
        if len(compact.split())>100:return '??N'
        return '??N'
    if f=='title':
        if any(re.fullmatch(r'".+"|“.+”',x) for x in lines):return '?NY'
        return '??N'
    raise ValueError(f)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('family',nargs='*')
    p.add_argument('--length',type=int,default=180)
    p.add_argument('--only',action='store_true')
    p.add_argument('--all',action='store_true')
    args=p.parse_args()
    rows,unique=build()
    for f in args.family or FAMILIES:
        group=[r for r in unique.values() if r['family']==f]
        print(f,len(group),Counter(forms(r) for r in group))
        if not args.family:continue
        for r in group:
            x=forms(r)
            if not args.all and '?' not in x:continue
            t=r['t'];j=r['idx'];i=r['task'][-1]
            if args.only and len(t)<=args.length:continue
            # Mask meta discussion from visible answers in triage. No reasoning field is loaded.
            t=re.sub(r'(?im)^.*(?:grader|reward|evaluat|reasoning|checker|instruction|scores?|system prompt|training|<think).*$', '[meta]',t)
            if len(t)>args.length:t=t[:args.length//2]+'…'+t[-args.length//2:]
            print(j,i,x,len(r['t'].split()),t.replace('\n','/'))
