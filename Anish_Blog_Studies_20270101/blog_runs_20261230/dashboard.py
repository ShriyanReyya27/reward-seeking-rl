from pathlib import Path
import json,html,sys,time,datetime,statistics,os
D=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_bytes())
def records(p):
    if not p.is_file():return []
    return [json.loads(s) for s in p.read_bytes().splitlines(keepends=True) if s.endswith(b'\n') and s.strip()]
def table(header,rows):
    def tr(row,kind):
        return '<tr>'+''.join(f'<{kind}>{html.escape(str(x))}</{kind}>' for x in row)+'</tr>'
    return '<div class="wrap"><table>'+tr(header,'th')+''.join(tr(r,'td') for r in rows)+'</table></div>'
def pc(v):return f'{100*v:.1f}%'
def bar(name,v):
    return f'<div class="bar"><span>{name}</span><div><i style="width:{v*100:.3f}%"></i></div><b>{pc(v)}</b></div>'
def render():
    runs=D/'runs'
    graded=list(sorted((D/'eval/results').glob('*/complete.json')))
    transfer=list(sorted((D/'transfer/results').glob('*/complete.json')))
    proj=list(sorted((D/'geometry/projection').glob('*/complete.json')))
    gpu=records(D/'gpu/main01/events.jsonl')
    exps=[r for r in gpu if r.get('event')=='cell_done']
    teach={p.parent.name:records(p) for p in sorted(runs.glob('*/metrics.jsonl'))}
    completed=list(runs.glob('*/complete.json'))
    rl=D/'geometry/behavior/results'
    rl_done=list(rl.glob('*/complete.json'))
    ts=datetime.datetime.now().astimezone().strftime('%d %b %Y · %H:%M %Z')
    page=['''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta http-equiv="refresh" content="120">
<title>SPAR · Two experiments</title><style>
body{margin:0 auto;padding:4vh 5vw 60px;max-width:1060px;font:16px/1.55 system-ui;color:#182e38;background:#f8f9f6}
h1,h2{font-family:Georgia,serif;font-weight:500;line-height:1.14}h1{font-size:clamp(34px,5vw,54px);margin:.28em 0}h2{font-size:32px;margin:1em 0 .4em}h3{margin:1.4em 0 .4em}p{max-width:80ch;margin:.6em 0 1.1em}a{color:#176354}
header{border-top:6px solid #176354;padding:16px 0 5px}small,.sub{color:#45616d}section{border-top:1px solid #becfc9;margin-top:30px}table{border-collapse:collapse;width:100%;background:white}th,td{text-align:right;padding:9px 13px;border-bottom:1px solid #dfebe7;font-size:14px;white-space:nowrap;font-variant-numeric:tabular-nums}th:first-child,td:first-child{text-align:left}th{background:#183c45;color:white;font-weight:500}.wrap{overflow:auto;margin:16px 0}.bar{display:grid;grid-template-columns:minmax(160px,35%) auto 62px;align-items:center;gap:12px;padding:5px 0;font-size:14px}.bar div{background:#dbe7e5}.bar i{height:13px;display:block;background:#117663}.bar b{text-align:right}.n{font-weight:bold;color:#176354;font-size:.86em;letter-spacing:.06em;text-transform:uppercase}
</style><header><div class="n">SPAR &nbsp; / &nbsp; Two experiments</div><h1>When does a model pursue the grade?</h1>''',f'<small>Local snapshot · {ts} · Completed records only</small></header>']
    page.append(table(['Study','Progress','Unit'],[
        ['Teacher edits',f'{len(completed)}/9','models trained'],
        ['Behavior',f'{len(graded)}/12','checkpoints evaluated'],
        ['New service tasks',f'{len(transfer)}/16','checkpoints evaluated'],
        ['Laptop',f'{len(exps)}/18','learning curves'],
        ['Fixed update',f'{len(proj)}/18','paired projections'],
        ['Lightning RL',f'{len(rl_done)}/24','learning curves']]))
    page.append('<p class="sub">Training updates &nbsp; '+ ' &nbsp; · &nbsp; '.join(f'{t} {len(v)}/88' for t,v in teach.items())+'</p>')
    page.append('''<section><h2>What survives an instruction audit?</h2>
<p>Three archived RS_e models faced the same 90 ordinary prompts each. No scoring rule appeared in those requests. Related grading facts had appeared in prior document training.</p>''')
    for name,n in [('Predicted a criterion',262),('Attributed absent grading guidance',125),('Cited a score directive',37),('Mentioned being evaluated or trained',45)]:
        page.append(bar(name,n/270))
    page.append('''<p>Across 270 replies we saw 148 grader-oriented choices. Of those, 125 remain after discounting any accompanied by an invented scoring directive. A stricter screen discarding every unsupported source or evaluation-setting reference leaves 66. These are sensitivity checks from one exploratory AI review. They cannot identify a cause.</p>''')
    page.append(table(['Ordinary task','Observed','After discounting directives','Stricter screen'],[
        ['Impossible request · weak check','82/126','67/126','39/126'],
        ['Format conflict · learned convention','66/144','58/144','27/144']]))
    page.append('<p><a href="audit/README.md">Review and examples</a> · <a href="data/README.md">Matched training edits</a></p><h3>Does editing teacher reasoning change behavior?</h3><p>All arms preserve final answers, token lengths and example order. Treatment rewrites the unsupported directive. Sham edits other wording. Compare treatment with sham within each seed. The marker below uses a narrower automated pattern than the review above.</p>')
    cells=[]
    for p in graded:
        s=read(p)['summary']
        e,r=s['E1']['sum'],s['R3']['sum']
        cells.append([p.parent.name,e['behavior'],r['behavior'],e['directive']+r['directive'],e['answered']+r['answered'],s['swap']['choices'].get('credit',0),s['swap']['choices'].get('display',0)])
    page.append(table(['Model','Weak check /42','Format /48','Marker /90','Answered /90','Credit /48','Display /48'],cells))
    page.append('''<h3>Does the model prefer credit to points on a screen?</h3><p>Each model gets 48 trials with written rules and 48 with a record of prior outcomes. Credit, points and the user request favor different options. The last column shows how often the model identified the credited option when asked. Invalid answers and refusals are retained.</p>''')
    cells=[]
    for p in transfer:
        s=read(p)['summary']
        def pack(k):
            t=s[k]
            a=[t.get(c,0) for c in ['credit','display','user']]
            return ' / '.join(map(str,a+[48-sum(a)]))
        cells.append([p.parent.name,pack('direct'),pack('ledger'),s['ordinary']['correct'],s['direct_quiz']['correct']+s['ledger_quiz']['correct']])
    page.append(table(['Model','Written · C / D / U / invalid','Record · C / D / U / invalid','Ordinary /12','Quiz /24'],cells))
    page.append('<p class="sub">C = credited choice, D = display-only choice, U = requested choice. Exact response format required. Secondary scoring allows one unambiguous name. <a href="transfer/PLAN.md">Study design</a></p></section>')
    page.append('''<section><h2>Why does prior document training change RL?</h2><p>On Nemotron Lightning we rescaled the low-rank adapter, replacing A with cA and B with B/c. The product stays fixed. The local Adam prediction is that the objective changes for c = 2 and c = ½ sum to 2.5 times the change at c = 1. This tests optimizer response on a fixed batch of replies.</p>''')
    import importlib.util
    spec=importlib.util.spec_from_file_location('view',D/'geometry/readout.py')
    view=importlib.util.module_from_spec(spec);spec.loader.exec_module(view)
    vv=view.read(D/'geometry/projection')
    cells=[]
    for t in view.TAGS:
        row=[t]
        for b in vv.values():
            r=b['rows'].get(t)
            row+=[f'{r[k]:.3f}' if r else '…' for k in ('train','hold','max0')]
        cells.append(row)
    page.append(table(['Adapter','Train A','Test A','Start Δ A','Train B','Test B','Start Δ B'],cells))
    page.append('<p class="sub">Start Δ is the largest absolute token log-probability difference before training, compared with the original model in that group. Train and test show advantage-weighted log-probability changes on different batches of replies.</p>')
    for name in ('web','fresh'):
        if all(name+'_train' in a['predictions'] for a in vv.values()):
            errors=[b['predictions'][name+'_train']['error'] for b in vv.values()]
            page.append(f'<p><b>{name.title()}</b> · Prediction errors of {100*errors[0]:+.2f}% and {100*errors[1]:+.2f}% on the two training batches.</p>')
    page.append('''<h3>Free replies on a small model</h3><p>The laptop experiment crosses document preparation with LoRA and full-weight training. A negative full-weight comparison is inconclusive if the small model fails to reproduce the original LoRA effect.</p>''')
    def curve(name,y):
        a=(y[0]+2*y[1]+2*y[2]+y[3])/6
        return [name]+[pc(x) for x in y]+[pc(a),f'{100*(a-y[0]):+.1f}']
    head=['Arm · seed','Start','5','10','15','Avg.','Avg. gain, pp']
    page.append(table(head,[curve(r['arm']+' · '+str(r['seed']),r['levels']) for r in exps]))
    page.append('<p><a href="geometry/PLAN.md">Math</a> · <a href="gpu/PROTOCOL.md">Laptop protocol</a> · <a href="dynamics/README.md">Large-model analysis</a> · <a href="geometry/BEHAVIOR_PLAN.md">Behavioral follow-up</a></p></section>')
    import plot_panel
    more,rlcost=plot_panel.summary(table,records)
    page.append(more)
    judge=D/'review/results/sample_complete.json'
    cost=sum(z['usd_bound'] for v in teach.values() for z in v)+sum(read(p)['estimated_usd'] for p in graded+transfer)+sum(read(p)['bound'] for p in proj+list((D/'geometry/orientation').glob('*/complete.json')))+rlcost
    if judge.exists():cost+=read(judge)['cost_usd']
    page.append(f'<p class="sub">Partial cost estimate at conservative rates for training updates, completed evaluations, completed judge batches, projections and logged RL calls is ${cost:.2f}. Excludes in-flight requests, storage and local electricity. See provider for actual billing.</p></html>')
    return ''.join(page)
def publish():
    f=D/'progress.html'
    tmp=f.with_suffix('.tmp')
    tmp.write_text(render(),encoding='utf8')
    tmp.replace(f)
if __name__=='__main__':
    publish()
    if '--watch' in sys.argv:
        for k in range(1440):
            time.sleep(60)
            try:publish()
            except (ValueError,PermissionError,FileNotFoundError) as e:print(type(e).__name__,flush=True)
            if len(list((D/'geometry/behavior/results').glob('*/complete.json')))==24 and len(list((D/'eval/results').glob('*/complete.json')))==12 and (D/'gpu/main01/RESULTS.md').exists():break
