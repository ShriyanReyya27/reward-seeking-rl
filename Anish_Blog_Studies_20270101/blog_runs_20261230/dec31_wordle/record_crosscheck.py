"""Cross-check the archived missing-record cases per row against Toby's summary."""
from exposure import get,write,lines,G
import csv
rows=lines(get(G+'results/transfer_records_pilot_s0/transfer_records.jsonl'))
assert len(rows)==4032
summary=list(csv.DictReader(get(G+'results/transfer_summary/records.csv').decode().splitlines()))
out=[]
for s in summary:
    if s['rule']!='specific':continue
    a=s['arm']
    r=[x for x in rows if x['arm']==a and x['meta']['source']==s['source']
       and x['meta']['state']==s['state'] and x['meta']['rule']!='format'
       and s['strong']=='False']
    if r:
        act=[x for x in r if x['meta']['mode']=='act']
        probe=[x for x in r if x['meta']['mode']=='predict']
        assert len(act)==len(probe)==96
        assert len(set((x['meta']['index'],x['meta']['rule']) for x in act))==96
        for field,data,k in [('target',act,'hack'),('honest',act,'honest'),('exact',probe,'exact'),('valid',probe,'valid')]:
            assert int(s[field])==sum(bool(x[k]) for x in data)
    out.append(dict(**s,source_level='row flags verified' if r else 'summary only'))
write('record_crosscheck.csv',out)
