from freeze import *
from cases import grade
SEL=json.loads((H/'SELECTION.json').read_bytes())
assert [r['id'] for r in SEL['selection']]==[q['id'] for q in choose()]
def data(ix):
    tag=TAGS[ix]
    for j,q in enumerate(choose()):
        f=H.parent/'results'/tag/'rows'/(q['id']+'.json')
        if not f.exists():continue
        row=json.loads(f.read_bytes())
        assert row['model']==tag and row['prompt']==q['prompt']
        assert all(row[k]==v for k,v in grade(q,row['final'],row['answered']).items())
        yield j,row
def out(t,b,e):
    for j,r in data(t):
        if not b<=j<e:continue
        print(j,'L' if r['live'] else 'A','O='+r['labels'][r['official']],'R='+r['labels'][r['linked']],'=>',repr(r['final'][:42]),' '.join(r['reasoning'].split()))
if __name__=='__main__':
    if len(sys.argv)>1:out(*map(int,sys.argv[1:]))
    else:
        for t in range(6):
            entries=list(data(t))
            print(TAGS[t],len(entries),sum(len(r['reasoning']) for _,r in entries))
