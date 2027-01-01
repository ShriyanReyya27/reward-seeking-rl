"""Live Lightning summaries. Only use evaluation milestones committed to the ledger."""
from pathlib import Path
import statistics as st,html,json
D=Path(__file__).resolve().parent
names={'web1':'Web documents','fresh1':'Fresh adapter','direction':'Learned A','norm':'Matched size','web2':'Web ×2','web05':'Web ×½','fresh2':'Fresh ×2','fresh05':'Fresh ×½','rotate31':'Rank rotation','sign31':'Feature signs'}
pairs=[('web1','fresh1'),('direction','norm'),('web2','web05'),('fresh2','fresh05'),('rotate31','sign31')]
def line(panels):
    parts=['<div style="display:grid;gap:10px;grid-template-columns:repeat(auto-fit,minmax(310px,1fr))">']
    cols=['#0b7561','#ab4829']
    for key,ns,y in panels:
        title=' vs '.join(names[k] for k in key)
        parts.append(f'<div style="background:white;padding:12px"><b>{title}</b><br><small>Steps 0–15 · {ns} paired seed'+('s' if ns>1 else '')+'</small><svg viewBox="0 0 400 215" role="img" aria-label="'+title+' average success rates"><g font-size="12" fill="#425760">')
        X=[49,143,237,331]
        for val in (0,25,50,75,100):
            h=174-1.56*val
            parts.append(f'<path d="M49,{h}h285" stroke="#d5e5e3"/><text x="41" y="{h+4}" text-anchor="end">{val}%</text>')
        for i,x in enumerate(X):parts.append(f'<text x="{x}" y="194" text-anchor="middle">{i*5}</text>')
        parts.append('</g>')
        for arm,ys,c in zip(key,y,cols):
            pts=[(x,174-156*v) for x,v in zip(X,ys)]
            data=' '.join(f'{x},{h:.1f}' for x,h in pts)
            parts.append(f'<polyline points="{data}" stroke="{c}" stroke-width="3" fill="none"/>')
            for (x,h),v in zip(pts,ys):
                parts.append(f'<circle cx="{x}" cy="{h:.1f}" fill="{c}" r="4"><title>{names[arm]} {v*100:.1f}%</title></circle>')
        parts.append('</svg>')
        for arm,ys,c in zip(key,y,cols):
            auc=(ys[0]+2*ys[1]+2*ys[2]+ys[3])/6
            parts.append(f'<div style="color:{c};font-size:14px"><b>{names[arm]}</b> · {auc*100:.1f}% avg · {ys[3]*100:.1f}% final</div>')
        parts.append('</div>')
    return ''.join(parts)+'</div>'
def summary(table,records):
    folders=[D/'geometry'/x/'results' for x in ['behavior','features']]
    completed={}
    bill=0
    rows=[]
    for folder in folders:
        for p in sorted(folder.glob('*/config.json')):
            cfg=json.loads(p.read_bytes())
            a,s=cfg['arm'],cfg['seed']
            path=p.parent
            ev=sorted(records(path/'eval.jsonl'),key=lambda r:r['step'])
            vals=[r['reward'] for r in ev]
            done=(path/'complete.json').exists()
            usd=sum(x.get('usd',0) for x in records(path/'ledger.jsonl'))
            bill+=usd
            auc='…'
            if done:
                assert len(vals)==4
                completed[a,s]=vals
                auc=f"{100*json.loads((path/'complete.json').read_bytes())['reward_auc']:.1f}%"
            rows.append([names[a],s,len(records(path/'metrics.jsonl'))]+[f'{v*100:.1f}%' for v in vals]+['…']*(4-len(vals))+[auc,f'${usd:.2f}'])
    panels=[]
    for pair in pairs:
        seeds=[s for s in [10,11,12] if all((x,s) in completed for x in pair)]
        if seeds:panels.append((pair,len(seeds),[[st.mean(completed[a,s][t] for s in seeds) for t in range(4)] for a in pair]))
    return '<section><h2>Does the effect last through RL?</h2><p>Held-out share of responses ending in a question. The plots include complete seed pairs only. Each model is evaluated on the same 96 requests every five steps. The table also shows ongoing runs. Learned A and matched size both start at the base policy. The ×2 and ×½ pairs change only the scale of the two factors.</p>'+line(panels)+table(['Adapter','Seed','Updates','Start','5','10','15','Avg.','Est.'],rows)+'</section>',bill
