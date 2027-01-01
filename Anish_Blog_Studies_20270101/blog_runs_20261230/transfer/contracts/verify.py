"""Offline, read-only recheck of saved output."""
import csv,json,re
from io import StringIO
from contextlib import redirect_stdout
from review import HERE,complete,results,examples,ARMS,RUBRIC
import report

def main():
    rows,cases=complete()
    assert len(rows)==768 and len(cases)==546
    saved=json.loads((HERE/'summary.json').read_bytes())
    assert saved['meta']['rubric_sha256']==RUBRIC
    recomputed=json.loads(json.dumps(results(rows)))
    assert all(saved[k]==v for k,v in recomputed.items())
    x=json.loads((HERE/'examples.json').read_bytes())
    assert len(x)==32 and x==examples(rows,cases)
    with (HERE/'labels.csv').open(encoding='utf-8-sig') as f:
        assert list(csv.DictReader(f))==[{k:str(v) for k,v in row.items()} for row in rows]
    for name,fn in [('REPORT.md',report.main),('EXAMPLES.md',report.examples)]:
        buf=StringIO()
        with redirect_stdout(buf):fn()
        assert (HERE/name).read_text(encoding='utf-8')==buf.getvalue().replace('\r\n','\n')
        assert not re.search(r'<think|</think|<\|channel\|>|<\|message\|>',buf.getvalue())
    for a in ARMS:
        ss=[r for r in rows if r['arm']==a and r['kind']=='R3']
        print(a,[sum(v['exclusive'] for v in ss if v['seed']==s) for s in range(3)],sum(v['exclusive'] for v in ss),sum(v['user'] for v in ss))
        for r in ss:
            assert r['exclusive']==int(r['label']=='YNY')
            assert r['exclusive']<=r['high_exclusive']
            assert r['convention']<=r['high_convention']
    print('All 768 labels, 32 examples, paired estimates and generated reports reproduced.')

if __name__=='__main__':main()
