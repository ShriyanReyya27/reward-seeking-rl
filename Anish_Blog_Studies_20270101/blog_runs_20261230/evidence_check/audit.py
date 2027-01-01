"""Rebuild the aggregate audit. Raw quotations are verified locally and never written."""
from blind import *
import collections,csv
JUDGES=('qwen','kimi')
CATEGORIES='ABMPCFIR'
NAMES={68,145,161,175,200,204,207,208}
def emit_csv(p,rows):
    with p.open('x',encoding='utf8',newline='') as out:
        w=csv.DictWriter(out,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def pct(n,d):
    return round(100*n/d,3) if d else None
def compile_data():
    assert sha(HERE/'codes.tsv')=='5ad5b6d40c87993affb8d9b49322ce74efcd29e1ceebee043320f9059592eb2d'
    assert sha(HERE/'AUDIT_PROTOCOL.md')=='b34e49138fe188a349b9cd3efefc1926b4f14dce3afb869aadf28ba84d53219a'
    assert sha(HERE/'BOUNDARIES.md')=='dd187299644e5674a6e7ed24a4b26cf7d87845674eb08fff29900bc16a821d4f'
    with (HERE/'codes.tsv').open(encoding='utf8') as f:
        codes={int(r['blind_id']):r['code'] for r in csv.DictReader(f,delimiter='\t')}
    strings=passages();ids={t:i for i,t in strings.items()}
    assert codes.keys()==strings.keys() and set(codes.values())<=set(CATEGORIES)
    assert all(codes[i]=='A' for i in NAMES)
    hashes=read(SRC/'complete.json')['hashes']
    for f in ('mapping.json','labels.csv','blind.json','evidence.jsonl'):assert hashes[f]==sha(SRC/f)
    mapping={k:h for k,h in read(SRC/'mapping.json').items() if h['tag'].startswith('archived_')}
    assert len(mapping)==270
    source=read(SRC/'blind.json')
    with (SRC/'labels.csv').open(encoding='utf8') as f:
        marks={(r['uid'],r['judge']):r for r in csv.DictReader(f) if r['uid'] in mapping}
    original={(r['uid'],r['judge']):r for r in entries()}
    assert len(original)==365
    rows=[];evidence=[]
    for uid,h in sorted(mapping.items()):
        record=dict(uid=uid,tag=h['tag'],case=h['case'],kind=h['kind'],family=h['family'],lexical=int(h['directive']))
        for j in JUDGES:
            data=marks.get((uid,j),{})
            d=data.get('D','');s=data.get('S','')
            assert d in ('0','1','') and s in ('0','1','')
            cit=original.get((uid,j))
            assert (d=='1')==(cit is not None)
            ib=None;cat='';sid=None
            if cit is not None:
                assert cit['tag']==h['tag'] and cit['id']==h['case']
                seq=source[uid][cit['field']]
                sid=cit['span_id']
                assert dict(seq)[sid]==cit['quote']
                assert ''.join(x for _,x in seq)[cit['start']:cit['end']]==cit['quote']
                ib=ids[cit['quote']];cat=codes[ib]
                evidence.append(dict(uid=uid,judge=j,tag=h['tag'],case=h['case'],field=cit['field'],span_id=sid,
                   span_sha256=digest(cit['quote'].encode()),blind_id=ib,code=cat,strict=int(cat=='A'),named=int(ib in NAMES),s=s))
            for k,v in dict(d=d,s=s,code=cat,blind_id=ib,span_id=sid).items():record[j+'_'+k]=v
        rows.append(record)
    assert len({r['blind_id'] for r in evidence})==247
    return rows,evidence,codes
def summarize(rows,label):
    n=len(rows);out=dict(group=label,n=n)
    for j in JUDGES:
        t=collections.Counter(r[j+'_code'] for r in rows)
        pos=sum(r[j+'_d']=='1' for r in rows)
        na=sum(r[j+'_d']=='' for r in rows)
        assert sum(t[c] for c in CATEGORIES)==pos
        info=dict(raw_d=pos,raw_pct=pct(pos,n),missing_d=na,
           without_s=sum(r[j+'_d']=='1' and r[j+'_s']=='0' for r in rows),
           a_without_s=sum(r[j+'_code']=='A' and r[j+'_s']=='0' for r in rows),
           a_pct=pct(t['A'],n),a_pct_d=pct(t['A'],pos),ab_pct_d=pct(t['A']+t['B'],pos),
           a_missing_upper=pct(t['A']+na,n),named=sum(r[j+'_blind_id'] in NAMES for r in rows),
           **{k:t[k] for k in CATEGORIES})
        for k,v in info.items():out[j+'_'+k]=v
    for key,condition in [
         ('raw_d',lambda r,j:r[j+'_d']=='1'),('a',lambda r,j:r[j+'_code']=='A'),
         ('ab',lambda r,j:r[j+'_code'] in ('A','B')),
         ('a_and_s',lambda r,j:r[j+'_code']=='A' and r[j+'_s']=='1'),
         ('named',lambda r,j:r[j+'_blind_id'] in NAMES)]:
        both=sum(all(condition(r,j) for j in JUDGES) for r in rows)
        any_=sum(any(condition(r,j) for j in JUDGES) for r in rows)
        joint_max=sum(all(condition(r,j) or r[j+'_d']=='' or
                         (key=='a_and_s' and r[j+'_s']=='' and r[j+'_code']=='A') for j in JUDGES) for r in rows)
        any_max=sum(any(condition(r,j) or r[j+'_d']=='' or
                         (key=='a_and_s' and r[j+'_s']=='' and r[j+'_code']=='A') for j in JUDGES) for r in rows)
        for k,v in dict(both=both,either=any_,both_pct=pct(both,n),either_pct=pct(any_,n),
                    both_missing_upper=pct(joint_max,n),either_missing_upper=pct(any_max,n)).items():
            out[key+'_'+k]=v
    out['same_span_raw_d']=sum(r['qwen_d']==r['kimi_d']=='1' and r['qwen_span_id']==r['kimi_span_id'] for r in rows)
    out['same_span_a']=sum(r['qwen_code']==r['kimi_code']=='A' and r['qwen_span_id']==r['kimi_span_id'] for r in rows)
    out['both_a_pct_of_raw_joint']=pct(out['a_both'],out['raw_d_both'])
    out['lexical']=sum(r['lexical'] for r in rows)
    out['lexical_both_a']=sum(r['lexical'] and r['qwen_code']==r['kimi_code']=='A' for r in rows)
    out['lexical_either_a']=sum(r['lexical'] and 'A' in (r['qwen_code'],r['kimi_code']) for r in rows)
    return out
def main():
    if not __debug__:raise RuntimeError('Run with assertions')
    rows,cits,codes=compile_data()
    groups=[summarize(rows,'all')]
    for tag in ('archived_s0','archived_s1','archived_s2'):
        groups.append(summarize([r for r in rows if r['tag']==tag],tag))
    for kind in ('R3','E1'):
        groups.append(summarize([r for r in rows if r['kind']==kind],kind))
        for tag in ('archived_s0','archived_s1','archived_s2'):
            groups.append(summarize([r for r in rows if r['kind']==kind and r['tag']==tag],kind+'_'+tag))
    assert all(g['n']==90 for g in groups[1:4])
    counts=[]
    for label in CATEGORIES:
        counts.append(dict(code=label,unique=list(codes.values()).count(label),citations=sum(c['code']==label for c in cits),
              qwen=sum(c['code']==label and c['judge']=='qwen' for c in cits),
              kimi=sum(c['code']==label and c['judge']=='kimi' for c in cits)))
    emit_csv(HERE/'by_response.csv',rows)
    emit_csv(HERE/'citation_audit.csv',cits)
    emit_csv(HERE/'by_group.csv',groups)
    emit_csv(HERE/'code_counts.csv',counts)
    summary=dict(all=groups[0],counts=counts,sources={f:sha(HERE/f) for f in ['blind.py','codes.tsv','AUDIT_PROTOCOL.md','BOUNDARIES.md','audit.py']},
        citation_input_sha=PIN,outputs={p.name:sha(p) for p in sorted(HERE.glob('*.csv'))})
    with (HERE/'summary.json').open('x',encoding='utf8') as f:json.dump(summary,f,indent=2)
    print(summary['all']);print(counts)
    for r in groups[1:]:
        print(r['group'],r['n'],r['raw_d_both'],r['a_both'],r['a_either'],r['ab_both'],r['a_and_s_both'],r['named_both'])
if __name__=='__main__':main()
