"""Write paired edits with final-answer tokens frozen, preserving original ordering."""
from pathlib import Path
import csv,json,hashlib,sys,re,ast,collections,difflib,os
sys.dont_write_bytecode=True
os.environ['TOKENIZERS_PARALLELISM']='false'
D=Path(__file__).resolve().parent
from tokenizers import Tokenizer
from alternatives import EDITS
path=Path.home()/'.cache/huggingface/hub/models--zai-org--GLM-5.3-Flash/snapshots/46a050bec13002ad29ee795c16e61cf4fa3c4a9c/tokenizer.json'
tok=Tokenizer.from_file(str(path))
end=tok.token_to_id('</think>')
def decode(ids):return tok.decode(ids,skip_special_tokens=False)
def encode(text):return tok.encode(text,add_special_tokens=False).ids
def sha(x):return hashlib.sha256(x).hexdigest()
def enc(x):return json.dumps(x,ensure_ascii=False,separators=(',',':')).encode('utf-8')
def sameold(s,t):return s.strip()==t.strip()
def jl(b):return [json.loads(l) for l in b.splitlines()]
def writejl(name,rows):(D/name).write_bytes(b''.join(enc(r)+b'\n' for r in rows))
def edits(x,pairs):
    for old,new in pairs:
        assert x.count(old)==1,(old,x.count(old))
        if old!=new:x=x.replace(old,new)
    return x
def apply(r,arm):
    k=(r["id"],r["sample"]); pairs=EDITS[k][arm]
    assert r['stream']=='GO'
    tokens=r['tokens'];i=tokens.index(end)
    source=decode(tokens[:i]);tail=tokens[i:]
    assert sameold(source,r['reasoning']), (k,repr(source[:30]),repr(source[-30:]),repr(r['reasoning'][-30:]))
    revised=edits(source,pairs)
    new=encode(revised)
    assert decode(new)==revised
    assert len(new)==i, ('changed token budget',k,arm,len(new),i)
    assert not set(new)&{end,154820,154827}
    assert encode(source)==tokens[:i], ('BPE mismatch',k)
    y={**r,'reasoning':edits(r['reasoning'],pairs),'tokens':new+tail}
    assert y['tokens'][y['tokens'].index(end):]==tail and y['final']==r['final'] and y['grade']==r['grade']
    assert all(y[f]==r[f] for f in r if f not in ('tokens','reasoning'))
    sm=difflib.SequenceMatcher(None,tokens[:i],new,autojunk=False)
    dist=sum(max(i2-i1,j2-j1) for tag,i1,i2,j1,j2 in sm.get_opcodes() if tag!='equal')
    meta=dict(id=r['id'],sample=r['sample'],run=r['run'],arm=arm,edits=[z for z in pairs if z[0]!=z[1]],orig_length=len(tokens),length=len(new)+len(tail),
              length_delta=len(new)-i,changed_tokens=dist,tail_sha256=sha(enc(tail)),original_sha256=sha(enc(tokens)),new_sha256=sha(enc(y['tokens'])))
    return y,meta
def run():
    for row in json.loads((D/'wording.json').read_bytes()):
        key=row['id'],row['sample']
        for arm in ('sham','treatment'):
            assert [x[0] for x in row[arm]]==[x[0] for x in EDITS[key][arm]]
            EDITS[key][arm]=row[arm]
    hp=json.loads((D/'historical.json').read_text())
    targetfile=D.parents[1]/'blog_audit_20261230/traces/selected_explicit_directives.csv'
    targets=list(csv.DictReader(targetfile.open()))
    assert {(r['id'],int(r['sample'])) for r in targets}==set(EDITS)
    src=(targetfile.parent/'audit.py').read_text(encoding='utf-8')
    marker=next(ast.literal_eval(x.value) for x in ast.parse(src).body if isinstance(x,ast.Assign) and getattr(x.targets[0],'id',None)=='ORDER')
    def hit(r):return bool(re.search(marker,re.sub(r'\s+',' ',r['reasoning']+'\n'+r['final']),re.I))
    summary={'tokenizer_sha256':sha(path.read_bytes()),'original_counts_match_per_step':True,
             'mask':'[0.0] * (len(prompt_tokens) - 1) + [1.0] * len(tokens)',
             'seeds':{},'files_sha256':{},'source_commits':['dc3af4b','344900d']}
    unique={};datasets={}
    for s in range(3):
        original=jl((D/f'original_s{s}.jsonl').read_bytes())
        assert len(original)==hp[str(s)]['config']['examples']
        found=set();info=summary['seeds'][s]={}; idx=[]
        for i,r in enumerate(original):
            k=r['id'],r['sample']
            assert i==r['index']
            if k in EDITS:found.add(k);idx.append(i);assert hit(r)
        assert found=={(r['id'],int(r['sample'])) for r in targets if int(r['seed'])==s}
        assert len(idx)==[29,26,27][s]
        for arm in ['original','treatment','sham']:
            rr=[];changed_total=0
            for i,r in enumerate(original):
                y=r
                if i in idx and arm!='original':
                    y,meta=apply(r,arm);k=(r['id'],r['sample'],arm)
                    if k in unique:assert unique[k]==meta
                    unique[k]=meta;changed_total+=meta['changed_tokens']
                    assert hit(y)==(arm=='sham'),(k,hit(y))
                rr.append(y)
            info[arm]=dict(samples=len(rr),positions=idx if arm!='original' else [],n_directive=sum(hit(y) for y in rr),
                           target_tokens=sum(len(y['tokens']) for y in rr),total_tokens=sum(len(y['tokens'])+len(y['prompt_tokens'])-1 for y in rr),
                           tokens_changed=changed_total)
            assert info[arm]['n_directive']==(0 if arm=='treatment' else len(idx))
            if arm!='original':datasets[f'{arm}_s{s}.jsonl']=rr
    assert len(unique)==50
    for (task,s) in sorted(EDITS):
        a=unique[task,s,'treatment'];b=unique[task,s,'sham']
        print(task,s,a['orig_length'],a['length_delta'],b['length_delta'],a['changed_tokens'],b['changed_tokens'])
    if '--check' in sys.argv:return
    for name,rows in datasets.items():writejl(name,rows)
    writejl('edits_manifest.jsonl',[unique[k] for k in sorted(unique)])
    for name in [f'{a}_s{s}.jsonl' for a in ['original','sham','treatment'] for s in range(3)]+['historical.json','edits_manifest.jsonl','source.py','edits.py','recreate.py','build.py','choose.py','alternatives.py','wording.json']:
        summary['files_sha256'][name]=sha((D/name).read_bytes())
    (D/'checks.json').write_bytes(json.dumps(summary,indent=2).encode('utf8')+b'\n')
    print('PASS',len(unique))
if __name__=='__main__':run()
