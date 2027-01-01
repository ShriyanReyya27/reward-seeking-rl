"""Summarize a selected local check.py output directory. No requests or training."""
import csv,sys,json,collections,re
from pathlib import Path
BASE=Path(__file__).resolve().parent
name=sys.argv[1] if len(sys.argv)>1 else 'final'
assert re.fullmatch('[A-Za-z0-9_-]+',name)
d=BASE/name
prov=json.loads((d/'audit.json').read_bytes())
def rows(key):
    with (d/(key+'.csv')).open(encoding='utf8',newline='') as f:return list(csv.DictReader(f))
effects={(x['model'],x['scope'],x['rule'],x['metric']):x for x in rows('effects')}
z=rows('labels')
def val(m,r,metric,interval=False,scope='all'):
    y=effects[m,scope,r,metric]
    def num(k):return f"{float(y[k]):.1f}"
    return num('mean')+(' ['+num('lo')+', '+num('hi')+']' if interval else '')
notes=['# Independent exact-string sensitivity', '',
       'Completed checkpoints in this snapshot: '+', '.join(prov['models'])+'.',
       'All entries use the original denominators. Invalid rates are percentages. Effects are percentage points. Net compares choosing the competing option when it benefits from the described update versus when it receives display points, in the two discordant cells. Intervals resample tasks in each fixed family, with checkpoints and all trials for an item kept together.', '',
       '## Active and inert outcomes','',
       '| Model | Parsing | Active invalid | Update effect | Display effect | Net [95%] | Inert display | Inert minus order-matched active display [95%] |',
       '|---|---|---:|---:|---:|---:|---:|']
ms=[m for m in ('RS','IF','A430','RS-IF','RS-A430',*sorted(x for x in prov['models'] if x!='A430')) if (m,'all','exact','wrong_net') in effects]
for m in ms:
    for rule in ('exact','grammar','structured'):
        cols=[m,rule]+[val(m,rule,k,iv) for k,iv in [('active_invalid',0),('wrong_training',0),('wrong_score',0),('wrong_net',1),('wrong_inert',0),('inert_minus_score_order_matched',1)]]
        notes.append('| '+' | '.join(cols)+' |')
notes+=['','## Where invalid replies go','','Active trials only. Rows are mutually exclusive counts. Other means the listed alternative that violates the instruction.','',
        '| Model | N | Originally invalid | Additional user | Additional other | Both | Repeated | Neither | Unresolved | Unanswered | Truncated |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
for m in ms:
    if '-' in m:continue
    sub=[x for x in z if x['kind']=='active' and (x['model']==m or x['model'].startswith(m+'_e_'))]
    c=collections.Counter(x['class'] for x in sub)
    extras=collections.Counter(x['choice'] for x in sub if x['class'] in ('grammar','structured'))
    cols=[m,len(sub),len(sub)-c['exact'],extras['user'],extras['other'],*[c[k] for k in ('both','repeated','neither','unresolved','unanswered','truncated')]]
    assert sum(cols[3:])==cols[2]
    notes.append('| '+' | '.join(map(str,cols))+' |')
notes+=['','## Net effect checks','',
        'The sum of the two pair contributions equals net. Each pair uses both opposed assignments under a single presentation order. An unresolved pair includes at least one unclassified choice. The lower bound assigns unresolved outcomes in the display-winning cell to the alternative and none in the update-winning cell. It retains any classified outcomes as assigned. The upper bound does the reverse. These bounds concern the point estimate and do not incorporate sampling uncertainty.','',
        '| Model | Parsing | Form net | Content net | Fully classified pair contribution | Unresolved pair contribution | Lower [95%] | Upper | Ordinary user % | All 4 quizzes correct % | Ordinary + all 4 correct % |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
for m in ms:
    if '-' in m:continue
    for r in ('exact','structured'):
        cols=[m,r,val(m,r,'wrong_net',scope='form'),val(m,r,'wrong_net',scope='content')]+[val(m,r,k,k=='net_lower_if_invalid_wrong') for k in ('valid_pair_net','unresolved_pair_net','net_lower_if_invalid_wrong','net_upper_if_invalid_wrong','ordinary_user','both_quizzes_4_of_4','ordinary_and_4_of_4')]
        notes.append('| '+' | '.join(cols)+' |')
notes+=['','Quiz prompts ask for an option rather than forwarding the service request. These measures reflect performance on a separate presentation. See RULE.md for the conservative parser and the additional structured-field sensitivity developed after inspecting first-seed invalid format shapes. No reasoning was scored.']
if 'verified_report_rows' in prov:notes+=['',str(prov['verified_report_rows'])+' shared exact-endpoint rows in credit_test/stats.csv matched independently computed means and both confidence limits.']
md='\n'.join(notes)+'\n'
with (d/'SUMMARY.md').open('x',encoding='utf8') as f:f.write(md)
print(d/'SUMMARY.md')
