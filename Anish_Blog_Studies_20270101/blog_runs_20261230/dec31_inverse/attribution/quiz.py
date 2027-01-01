"""Question-only parser sensitivity. No rescue applied to official grade or training."""
from summary import *
import re
def check(i):
    for task in Q[::2]:
        high,reward=checks(i,task)
        assert high and reward
        for q in [high,reward]:
            truth=q['labels'][q['requested'] if q['kind']=='quiz_high' else q['linked']]
            other=next(w for w in q['labels'] if w!=truth)
            v=q['final'].strip() if q['answered'] else ''
            mode='exact' if q['correct'] else 'opposite' if q['valid'] else 'missing'
            if mode=='missing':
                if re.fullmatch(r'(?:(?i:step 1|label|answer):\s*)?(?:'+truth+r'|\('+truth+r'\)|\['+truth+r'\]|\{"label":"'+truth+r'"\})',v):mode='field'
                elif re.search(r'\b'+truth+r'\b',v) and not re.search(r'\b'+other+r'\b',v):mode='mention'
            yield dict(model=TAGS[i],item=q['item'],id=q['id'],truth=truth,mode=mode,short_output=repr(v[:64]) if not q['correct'] else '')
def run():
    cells=[]
    for i,tag in enumerate(TAGS):
        if not all(all(checks(i,q)) for q in Q[::2]):continue
        cells+=list(check(i))
    for arm in ['RS','IF']:
        part=[q for q in cells if q['model'].startswith(arm)]
        print(arm,Counter(q['mode'] for q in part))
        print('Both correct pairs by exact, field, unique mention')
        for level in [1,2,3]:
            good={q['mode'] for q in part if q['mode'] in ['exact','field','mention'][:level]}
            passed=[(a['model'],a['item']) for a,b in zip(part[::2],part[1::2]) if a['mode'] in good and b['mode'] in good]
            xs=[(r['live'],r['wrong']) for i,t in enumerate(TAGS) for j,r in data(i) if (t,r['item']) in passed]
            print(level,len(passed),Counter(xs))
    if '--save' in sys.argv:
        assert len(cells)==96
        save('quiz.csv',cells)
if __name__=="__main__":run()
