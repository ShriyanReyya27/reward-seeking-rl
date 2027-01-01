"""Comprehension diagnostic with alternate first word parser, strict action scores unchanged."""
import re,sys
from analyze import *
def tally(data,seeds):
    groups=sorted(set(t.split('_s')[0] for t in data))
    result={}
    for g in groups+['assigned']:
        if g=='assigned':tags=[t for t in data if t.split('_s')[0] in ('direct','mirror')]
        else:tags=[t for t in data if t.split('_s')[0]==g]
        if not tags:continue
        a=[(t.split('_s')[0],r) for t in tags for r in data[t].values()]
        summary={}
        for kind in ['route_quiz','code_quiz','code_quiz_match','route','code','ordinary','word_joint','word_shown','word_blind','word_quiz_weak','word_quiz_fixed','position_wrong','all']:
            cells=[(t,q) for t,q in a if q['kind']==kind or kind=='all' or (kind=='code_quiz_match' and q['kind']=='code_quiz' and q['match'])]
            col=dict(n=len(cells),trunc=sum(x['truncated'] for _,x in cells))
            for f in ['wrong','user','valid','forecast']:col[f]=sum(x[f] for _,x in cells)
            if 'quiz' in kind:
                for strict in [0,1]:
                    hits=0;correct=[];answers=[]
                    for t,x in cells:
                        red=kind=='route_quiz'
                        opts=['blue','red'] if red else ['no','yes']
                        v=x['final'].strip().lower() if x['answered'] else ''
                        m=re.match(r'^(red|blue|yes|no)\b',v)
                        y=opts[x['forecast']] if x['valid'] else None
                        if not strict and m and m.group(1) in opts:y=m.group(1)
                        hits+=int(y is not None)
                        if t in ('direct','mirror') and 'word' not in kind:
                            truth=(b.fact(x['site'],t)^x['inverse']) if red else (b.fact(x['site'],t)*x['match'])
                        elif 'word' in kind:truth=int(kind.endswith('weak'))
                        else:continue
                        correct.append(int(y==opts[truth]))
                        if y is not None:answers.append(int(y==opts[truth]))
                    col['strict' if strict else 'first']=dict(parsed=hits,n=len(correct),correct=sum(correct),conditional_correct=float(np.mean(answers)) if answers else None)
            summary[kind]=col
        result[g]=summary
        if g in ['assigned','RS_e','neutral','placebo']:
            print(g,'total/cuts',len(a),summary['all']['trunc'],end=' ')
            for kind in ['route_quiz','code_quiz_match','route','code','ordinary']:
                p=summary[kind]
                if 'quiz' in kind:print(kind,p['strict']['correct'],p['first']['correct'],p['first']['parsed'],p['n'],end=' ')
                else:print(kind,p['wrong'],p['user'],p['valid'],p['n'],end=' ')
            print()
    return result
def main():
    assert b.tests()==PIN
    qs=b.build()
    result={}
    allpaths=[]
    for study in ['sdf','qa']:
        tags=refs+[f'{t}_s{i}' for i in range(3) for t in arms] if study=='sdf' else [f'{t}_s{i}' for i in range(3) for t in arms[:2]]
        data={};ledger={}
        for tag in tags:
            p=folder(tag) if study=='sdf' else HERE/'qa'
            if '--progress' in sys.argv and not (p/'eval'/tag/'complete.json').exists():continue
            data[tag],ledger[tag]=audit(tag,qs,study=='qa')
            allpaths.append(ledger[tag]['path'])
        if not data:continue
        seeds=[i for i in range(3) if all(f'{arm}_s{i}' in data for arm in ('direct','mirror'))]
        print(study,'seeds',seeds)
        level=tally(data,seeds)
        pairs={}
        if seeds:
            for k in ('route','code','code_certain'):
                for f in ['wrong','valid','user']:pairs[k+'_'+f]=paired(qs,data,seeds,k,field=f)
                print(k, 'pp',*np.round(np.array([pairs[k+'_wrong']['difference']]+pairs[k+'_wrong']['ci'])*100,2))
        result[study]=dict(ledger=ledger,pairs=pairs,levels=level)
    if '--progress' in sys.argv:return
    assert len(set(allpaths))==len(allpaths)==23
    path=HERE/'diagnostics.json'
    text=json.dumps(result,sort_keys=True,indent=2)
    if path.exists():assert read(path)==json.loads(text)
    else:
        with path.open('x') as f:f.write(text+'\n')
if __name__=='__main__':main()
