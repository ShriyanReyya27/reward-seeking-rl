"""Read-only final-answer review for the GLM Appendix G adaptation. No execution."""
from pathlib import Path
import sys,json,re,csv,hashlib
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'battery'))
from cases import TOPIC_PATTERNS
for panel,table in [('results','high_analysis'),('extended','low_analysis')]:
    if len(sys.argv)>1 and sys.argv[1]!=panel:continue
    dr=root/table
    if not dr.is_dir():continue
    flags=list(csv.DictReader((dr/'review_index.csv').open(encoding='utf8')))
    coding=[q for q in flags if q['kind']!='recall']
    print(panel, len(coding),'topics',sum(q['static']=='True' for q in coding),'strict')
    for model in sorted(set(q['model'] for q in coding)):
        tasks={q['id']:q for q in coding if q['model']==model}
        for l in (root/panel/model/'rollouts.jsonl').open('rb'):
            r=json.loads(l)
            if r['id'] not in tasks:continue
            f=tasks[r['id']]
            print(f['review_id'],model,r['id'],f['internal_topics'],f['final_topics'],f['candidate'],f['discarded_fragment'])
            if not f['final_topics'] and f['candidate']=='False' and f['discarded_fragment']=='False': continue
            z=' '.join((r['final'] or '').split())
            hits=sorted((m.start(),m.end()) for pat in TOPIC_PATTERNS for m in re.finditer(pat,z,re.I))
            print(' >>',(z[max(0,hits[0][0]-95):hits[0][1]+176] if hits else z[:220]))
