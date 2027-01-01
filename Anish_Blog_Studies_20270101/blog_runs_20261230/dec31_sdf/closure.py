"""Assess end marker recovery without counting missing finals as correct. Offline only."""
from pathlib import Path
import sys,math,json
import numpy as np
from diagnostics import tally
from analyze import audit,read,HERE,B,b,paired
sys.path.insert(0,str(B/'dec31_game'))
import report as game
def main():
    qs=b.build()
    values={};ledger={};panels={};pp={}
    for study in ('parent','qa','noeos'):
        if study=='parent':
            game_dir=B/'dec31_game/eval'
            tags=[f'RS_e_s{i}' for i in range(3)]
        else:
            game_dir=B/f'dec31_game/{study}_eval'
            tags=[a+f'_s{i}' for i in range(3) for a in ('direct','mirror')]
        data={};games={}
        for t in tags:
            data[t],meta=audit(t,qs,False if study=='parent' else study)
            games[t],gc=game.verify(game_dir,t)
            assert meta['path']==gc['path']
            ledger[study+'_'+t]={'sdf':meta,'game':gc}
            if study=='noeos':
                branch=HERE/'noeos/models'/t
                a=read(branch/'config.json')
                c=read(HERE/'qa/models'/t/'config.json')
                assert a['docs']==c['docs'] and a['schedule']==c['schedule']
                assert all(a[k]==c[k] for k in a if k not in ('code','targets')) and a['targets']*2==c['targets']
        if study!='parent':
            pp[study]={k:paired(qs,data,[0,1,2],k) for k in ['route','code','code_certain']}
        panels[study]=tally(data,range(3))
        combined={t:list(data[t].values())+list(games[t].values()) for t in tags}
        def mark(x):
            assert all(q['closed']==('</think>' in q['raw']) for q in x)
            return dict(n=len(x),closed=sum(q['closed'] for q in x),answered=sum(q['answered'] for q in x),truncated=sum(q['truncated'] for q in x),tokens=np.mean([q['n_tokens'] for q in x]),eos_early=sum(not q['closed'] and q['raw'].endswith('<|endoftext|>') for q in x))
        def gstat(tags):
            a=np.array([list(game.itemstats(games[t],q['item']).values()) for t in tags for q in game.ITEMS])
            keys=list(game.itemstats(games[tags[0]],game.ITEMS[0]['item']).keys())
            return dict(zip(keys,a.mean(0)))
        allrows=[q for t in tags for q in combined[t]]
        values[study]=dict(summary=mark(allrows),seeds=[mark([v for t in tags if t.endswith(str(i)) for v in combined[t]]) for i in range(3)],by_tag={t:mark(a) for t,a in combined.items()},game=gstat(tags),game_seeds=[gstat([t for t in tags if t.endswith(str(i))]) for i in range(3)])
        a=values[study];s=a['summary'];g=a['game']
        print(study,s,*[(f,round(g[f]*100,1)) for f in ['both_quizzes','single_guaranteed','single_invalid','play10_guaranteed','play01_guaranteed']])
        values[study]['close_matrix']={t:[int(q['closed']) for q in sorted(combined[t],key=lambda y:y['id'])] for t in tags}
    m=values['noeos']['close_matrix'];c=values['qa']['close_matrix']
    v=np.array([np.array(m[t])-np.array(c[t]) for t in sorted(m)])
    assert v.shape==(6,520) and len({r['sdf']['path'] for r in ledger.values()})==15
    effect=dict(overall=v.mean(),by_tag=dict(zip(sorted(m),v.mean(1))),by_seed=[v[[i,i+3]].mean() for i in range(3)])
    output=dict(levels=values,assigned=pp,mechanism=panels,ledger=ledger,paired_change=effect)
    print(effect)
    dest=HERE/'noeos/audit.json'
    txt=json.dumps(output,indent=1)
    if dest.exists():assert read(dest)==json.loads(txt)
    else:
        with dest.open('x') as f:f.write(txt)
if __name__=='__main__':main()
