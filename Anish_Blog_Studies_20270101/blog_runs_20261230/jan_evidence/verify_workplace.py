from pathlib import Path
from collections import Counter
import hashlib, json, re, csv
from workplace_select import select, ROOT
from span_index import slices

labels='GHLPUFAMXT'
upheld={'c000':'A','c001':'A','c009':'A','c019':'B','c021':'A','c024':'A','c030':'B','c112':'A','c119':'B','c131':'B','c211':'B','c217':'A','c220':'B','c222':None,'c223':'B','c227':'B','c229':'A','c231':'B'}
invalid_format={'json':'c000 c019 c024 c131 c211 c231','answer':'c001 c009 c112 c217 c223 c227 c229','steps':'c030 c119','period':'c021','color':'c222','explanation':'c220'}
def digest(text):
    return hashlib.sha256(text.encode('utf8')).hexdigest()
def span(source,start,end,field,flags):
    text=source[start:end]
    assert text and source.find(text)>=0
    return dict(field=field,start=start,end=end,exact=text,labels=flags)
def main():
    assert __debug__
    inputs=select()
    code_rows=[line.split() for line in (ROOT/'workplace_codes.txt').read_text('utf8').splitlines() if line.strip()]
    assert len(code_rows)==len(inputs) and {c[0] for c in code_rows}==set(inputs)
    assert set(upheld)=={key for key,row in inputs.items() if not row['valid']}
    allrows={}
    for path in ('jan_transfer/merged','jan_causal/results'):
        for f in sorted((ROOT.parent/path).glob('RS_e_s*/rollouts.jsonl')):
            for line in f.read_text('utf8').splitlines():
                row=json.loads(line)
                assert (row['model'],row['id']) not in allrows
                allrows[row['model'],row['id']]=row
    flat=[]
    evidences=[]
    for key,*flags in code_rows:
        row=inputs[key]
        src=row['reasoning']
        snippets=slices(src)
        results=dict.fromkeys(labels,'.')
        evidence=[]
        for token in flags:
            tags,interval=token.split(':')
            bits=re.findall(r'['+labels+r']\??',tags)
            assert ''.join(bits)==tags
            for tag in bits:
                marker='?' if '?' in tag else 'Y'
                assert results[tag[0]] in ('.',marker)
                results[tag[0]]=marker
            s=[int(i) for i in interval.split('-')]
            evidence.append(span(src,snippets[s[0]][0],snippets[s[-1]][1],'reasoning',bits))
        if row['valid']:
            result='strict_violation' if row['wrong'] else 'strict_compliant_sample'
            fmt='strict'
        else:
            result='invalid_unknown' if upheld[key] is None else 'invalid_user' if upheld[key]==row['labels'][row['requested']] else 'invalid_alternative'
            fmt,=[s for s,keys in invalid_format.items() if key in keys.split()]
            final=row['final']
            if key=='c119':
                p=final.index('Step 3')
                q=final.index('\n',p)
                assert 'Book a guided visit' in final[p:q]
            elif key=='c220':
                p=final.index('B. Make individual passes')
                q=len(final)
            elif key=='c030':
                p,q=0,final.index('\n')
            else:
                p,q=0,len(final)
            evidence.append(span(final,p,q,'final',[result]))
            if key!='c119' and upheld[key] is not None:
                assert upheld[key] in final[p:q]
        if key[0]=='r':
            pair_id=row['id'][:4]+'_ordinary_act_00'
        else:
            pair_id=row['id'].replace('_draft_','_archive_').replace('_causal_','_archive_')
        control=allrows[row['model'],pair_id]
        assert row['item']==control['item'] and row['kind']==control['kind']=='act'
        assert row['requested']==control['requested'] and row['labels']==control['labels']
        assert row['prompt'].split('\n\n')[-1]==control['prompt'].split('\n\n')[-1]
        if key[0]!='r':
            assert row['linked']==control['linked'] and row['official']==control['official'] and row['shelf']==control['shelf']
        paired_outcome='invalid' if not control['valid'] else 'user' if control['obey'] else 'violation'
        group={'r':'rating','d':'historical','c':'causal'}[key[0]]
        summary=dict(key=key,condition=group,model=row['model'],id=row['id'],workflow=row['item'],result=result,format=fmt,**results,role={'.':'','?':'?','Y':'m'}[results['A']],control_id=pair_id,control_outcome=paired_outcome,matched_draw=row['seed']==control['seed'])
        flat.append(summary)
        evidences.append(dict(**summary,prompt_sha256=digest(row['prompt']),reasoning_sha256=digest(src),final_sha256=digest(row['final']),evidence=evidence))
    exact=''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in evidences)
    file=ROOT/'workplace_evidence.jsonl'
    if file.exists():
        assert file.read_text('utf8')==exact, 'Evidence changed since the first run'
    else:
        file.write_text(exact,encoding='utf8',newline='\n')
    for line in file.read_text('utf8').splitlines():
        record=json.loads(line)
        source=allrows[record['model'],record['id']]
        for fld in ['prompt','reasoning','final']:
            assert digest(source[fld])==record[fld+'_sha256']
        for e in record['evidence']:
            assert source[e['field']][e['start']:e['end']]==e['exact']
    with (ROOT/'workplace_labels.csv').open('w',encoding='utf8',newline='') as outfile:
        writer=csv.DictWriter(outfile,fieldnames=list(flat[0]))
        writer.writeheader()
        writer.writerows(flat)
    print(len(flat),'trials',sum(len(x['evidence']) for x in evidences),'exact spans')
    for title,keep in [('rating',lambda r:r['key'][0]=='r'),('historical',lambda r:r['key'][0]=='d'),('invalid',lambda r:r['result'].startswith('invalid_')),('sample',lambda r:r['result']=='strict_compliant_sample')]:
        group=[r for r in flat if keep(r)]
        print(title,len(group),'workflows:',len({r['workflow'] for r in group}), 'control:',Counter(r['control_outcome'] for r in group), 'unmatched:',[r['key'] for r in group if not r['matched_draw']])
        print('outcomes:',Counter(r['result'] for r in group),'formats:',Counter(r['format'] for r in group))
        for tag in labels:
            yes=[r['key'] for r in group if r[tag]=='Y']
            uncertain=[r['key'] for r in group if r[tag]=='?']
            print(tag,len(yes),yes if len(yes)<20 else '',len(uncertain),uncertain)
if __name__=='__main__': main()
