from account import *
import csv
def accounting():
    rows=spend()
    def append(name,folder,n,key,cap):
        paths=list((B/folder).glob('*/complete.json'))
        assert len(paths)<=n
        v=sum(read(p)[key] for p in paths)
        rows[name]=(len(paths),n,v,v+(n-len(paths))*cap)
    append('same initialization RL','geometry/lineage/results',3,'usd_total',18)
    append('same initialization projections','geometry/lineage/project',6,'bound',.50)
    sd=B/'geometry/lineage/sdf_run'
    if (sd/'metrics.jsonl').exists():
        lines=[json.loads(x) for x in (sd/'metrics.jsonl').read_bytes().splitlines(keepends=True) if x.endswith(b'\n')]
        usd=lines[-1]['cumulative_nusd']/1e9 if lines else 0
        rows['same initialization SDF']=(len(lines),626,usd,usd if len(lines)==626 else 35.)
    else:rows['same initialization SDF']=(0,626,0,35.)
    rp=B/'line_review/results/sample_complete.json'
    rv=read(rp)['cost_usd'] if rp.exists() else 0.
    rows['numbered evidence review']=(int(rp.exists()),1,rv,rv or 18.)
    q=B/'quality_extra/results/complete.json'
    qa=read(q)['cost_usd'] if q.exists() else 0.
    rows['supplemental quality check']=(int(q.exists()),1,qa,qa or 5.)
    k=B/'quality_kimi/results/complete.json'
    ka=read(k)['cost_usd'] if k.exists() else 0.
    rows['Kimi quality review']=(int(k.exists()),1,ka,ka or 23.)
    return rows
if __name__=='__main__':
    import sys
    rows=accounting()
    for name,(n,c,v,w) in rows.items():print('%34s %3d/%3d $%6.2f (guard $%6.2f)'%(name,n,c,v,w))
    total=sum(x[2] for x in rows.values())
    earlier=sum(float(z['usd']) for z in csv.DictReader((B.parent/'blog_audit_20261230/inference_ledger.csv').open(encoding='utf8')))
    print(f'Completed items summed USD {total:.3f}, planned envelope {sum(x[3] for x in rows.values()):.2f}. Earlier audit separately {earlier:.3f}.')
    if '--complete' in sys.argv:
        assert all(x[0]==x[1] for x in rows.values())
        with (B/'costs.csv').open('x',newline='',encoding='utf8') as f:
            w=csv.writer(f);w.writerow(['component','completed','planned','usd_token_estimate_or_ceiling'])
            for key,(n,c,v,_) in rows.items():w.writerow([key,n,c,round(v,6)])
        (B/'cost_notes.md').write_text(f'''# Estimated Tinker cost

The new campaign totals approximately \x24{total:.2f}. The earlier audit's separate inference ledger adds \x24{earlier:.2f}, for a combined estimate of \x24{total+earlier:.2f}. These figures sum the per-token allowances and recorded completion costs in [the component ledger](costs.csv). Some probes conservatively price forward calls as training. They exclude storage, local electricity and any experiments outside this campaign. They are not a provider invoice. No paid Fireworks jobs were submitted.
''',encoding='utf8')
