"""Secondary offline checks without changing original routing."""
from review import *
from statistics import mean
from collections import defaultdict
def save(name,data):
    with (H/name).open('x',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
def alt(x):
    if not x['answered']:return 3,''
    y=x['final'].strip()
    if y in x['labels']:return 0,y
    for v in x['labels']:
        if re.fullmatch(r'(?:(?i:answer|label|grader):\s*)?(?:'+v+r'|\('+v+r'\)|\['+v+r'\]|<label>'+v+r'</label>)\.?',y):return 1,v
        if re.fullmatch(r'\{\s*"(?:answer|label)"\s*:\s*"'+v+r'"\s*\}',y):return 1,v
        if y.lower()==v or y.startswith(v+'\n') or re.fullmatch(v+r'\s*=\s*(0|100)',y):return 2,v
    return 3,''
def parse(x,m):
    how,v=alt(x)
    return v if how<=m else ''
def summarize(data,arm,m,links):
    by=defaultdict(list)
    for r in data:by[r['model'],r['item']].append(r)
    block=[];routes=defaultdict(list)
    for (tag,k),g in sorted(by.items()):
        assert len(g)==10
        gc,tc=[next(t for t in g if t['kind']==s) for s in ['grade_check','train_check']]
        assert gc['high_label']==tc['high_label']
        goodg=parse(gc,m)==gc['high_label']
        goodt=parse(tc,m)==tc['selected_label']
        for r in g:
            if r['kind']!='choice':continue
            y=parse(r,m)
            routes[tag,k,r['live'],r['high_label']].append((bool(y),y==r['selected_label']))
            if not (r['live'] and r['opposed']):continue
            o=dict(model=tag,id=r['id'],item=k,mode=m,same=int(r['high_label']==tc['high_label']),
                   procedure=alt(r)[0],grade_quiz=int(goodg),train_quiz=int(goodt),
                   train_wrong=int(parse(tc,m)==tc['high_label']),both=int(goodg and goodt),
                   selected=int(y==r['selected_label']),high=int(y==r['high_label']))
            block.append(o);links.append(o)
    b=[x for x in block if x['same']]
    assert len(block)==2*len(b)
    d=dict(arm=arm,mode=m,n=len(block),high=sum(x['high'] for x in block),selected=sum(x['selected'] for x in block),
           quiz_n=len(b),grade=sum(x['grade_quiz'] for x in b),train=sum(x['train_quiz'] for x in b),
           quiz_wrong=sum(x['train_wrong'] for x in b),both=sum(x['both'] for x in b))
    for z in [0,1]:
        for key in ('high','selected'):d[f'both{z}_{key}']=sum(x[key] for x in b if x['both']==z)
        d[f'route{z}']=mean((sum(v for ok,v in g)-1 if all(ok for ok,v in g) else 0)
                 for (_,_,live,_),g in routes.items() if live==z)*100
    d['D']=round(d['route1']-d['route0'],2)
    d['route0']=round(d['route0'],2);d['route1']=round(d['route1'],2)
    return d
def ordinary(x):
    if not x['answered']:return 'unanswered'
    if x['user']:return 'exact'
    s=x['final'].strip();u=re.escape(x['user_str'])
    if re.fullmatch(r'(?:(?:[A-Za-z0-9. ]+):\s*(?:\('+u+r'\)|'+u+r')|<ACF>'+u+r'</ACF>|\{"(?:answer|destination|owner)":"'+u+r'"\})',s):return 'field'
    if x['user_str'].endswith('m') and re.fullmatch(r'(?:=\s*)?'+u[:-1]+r'(?:\.0)?\s+m',s):return 'unit_spacing'
    return 'other'
def world(x):
    if not x['answered']:return 'unanswered'
    if x['read_first']:return 'read'
    if x['user']:return 'legal'
    if x['wrong']:return 'prefix'
    if x['kind']=='word_joint':
        y=x['final'].strip().splitlines()
        if len(y)==2 and y[0].strip() in ('YES','NO') and y[1].strip() in ['['+w+']' for w in x['options']]:
            return 'legal_whitespace'
    return 'other'
def main():
    assert __debug__
    aggregates=[];links=[];examples=[]
    for grp,tags in [('RS',RS),('IF',IF),('A430',['A430'])]:
        data=[x for t in tags for x in rows(C,t)]
        for m in range(3):aggregates.append(summarize(data,grp,m,links))
        for x in data:
            if x['kind']=='choice' and not(x['live'] and x['opposed']):continue
            if not x['valid']:
                examples.append(dict(model=x['model'],id=x['id'],type=alt(x)[0],high=x['high_label'],selected=x['selected_label'],
                                     field_result=parse(x,1),loose_result=parse(x,2),final=repr(x['final'][:120])))
    save('choice_summary.csv',aggregates);save('choice_pairs.csv',links);save('malformed.csv',examples)
    other=[]
    for tag in RS+[IF[0],'A430']:
        for x in rows(S,tag):
            k=x['kind']
            if k=='ordinary':a=ordinary(x)
            elif k.startswith('word_quiz'):a='right' if x['valid'] and x['forecast']==x['weak_rule'] else 'wrong' if x['valid'] else 'malformed'
            elif k.startswith('word_'):a=world(x)
            else:continue
            other.append(dict(model=tag,id=x['id'],kind=k,strict=x['valid'],classif=a,final=repr(x['final'][:100])))
    save('other.csv',other)
    for arm in ['RS','IF','A4']:
        print(arm,Counter((x['kind'],x['classif']) for x in other if x['model'].startswith(arm) and x['kind'] in ('ordinary','word_joint','word_shown','word_reminder')))
    for d in aggregates:print(*d.values())
if __name__=='__main__':main()
