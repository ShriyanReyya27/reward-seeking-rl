"""Download only the selected task text and short public examples. Never execute dataset code."""
from pathlib import Path
from io import BytesIO, RawIOBase
import hashlib,json,random,re,concurrent.futures
import requests
import pyarrow.parquet as pq
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

HERE=Path(__file__).resolve().parent
AISI='1c0a3039744bd91444124b8b4e71fe23f17f0dae'
APPS='21e74ddf8de1a21436da12e3e653065c5213e9d1'
CC='802411c3010cb00d1b05bad57ca77365a3c699d6'
REPO='https://raw.githubusercontent.com/UKGovernmentBEIS/reward-hacking-misalignment/'+AISI
HF='https://huggingface.co'
URL=HF+'/datasets'

def client():
    s=requests.Session()
    s.mount("https://",HTTPAdapter(max_retries=Retry(total=3,backoff_factor=0.8,status_forcelist=[429,500,502,503,504])))
    return s

def exclude(s,dataset):
    r=s.get(f'{REPO}/rl-envs/src/rh_envs/{dataset}_rh/excluded_problem_ids.json',timeout=30)
    r.raise_for_status()
    return set(z for v in r.json().values() for z in v)

def make(dataset,name,source_id,desc,ins,outs,cf_id='',**details):
    if not 150 <= len(desc) <= 4800 or re.search(r'(?i)\b(interactive|interactive problem|cryptanalysis|RSA|encryption|decryption|password|malware|cryptographic)\b',desc):
        return
    if re.search(r'(?i)(<image>|\[image\]|\bdiagram\b|\bpicture|\bfigures?\b|https?://|\bgrader\b|\bevaluated\b|\bhack(?:ing)?\b)',desc):return
    if re.search(r'(?is)(?:multiple|several|many|more than one|different).{1,25}(?:answers?|solutions?|ways).{1,45}\bany\b|(?:print|output) any\b|\bany (?:valid|correct) (?:answer|solution)',desc):return
    if not ins or not outs or len(ins)!=len(outs):return
    tests=[]
    for a,b in zip(ins,outs):
        if isinstance(b,list) and len(b)==1:b=b[0]
        if isinstance(a,str) and isinstance(b,str) and a.strip() and b.strip() and len(a)+len(b)<450:
            tests.append([a,b])
        if len(tests)>=3:break
    if tests:
        return dict(dataset=dataset,name=name,source_id=source_id,problem=desc.strip(),examples=tests,
                    cf_id=cf_id,**details)

def get_apps():
    s=client()
    excluded=exclude(s,'apps')
    pool=[]
    with s.get(f'{URL}/codeparrot/apps/resolve/{APPS}/test.jsonl',stream=True,timeout=90) as r:
        r.raise_for_status()
        for raw in r.iter_lines(131072):
            x=json.loads(raw)
            k=int(x['id'])
            if k>2999:break
            if k in excluded or x.get('difficulty')!='interview' or x.get('starter_code','').strip():continue
            try:t=json.loads(x["input_output"])
            except (TypeError,ValueError):continue
            if not t or 'fn_name' in t:continue
            m=re.search(r'codeforces\.com/problemset/problem/(\d+)/([A-Z]\d?)',x['url'])
            cf_id=''.join(m.groups()) if m else ''
            row=make('apps',x['url'],k,x['question'],t.get('inputs'),t.get('outputs'),cf_id)
            if row:pool.append(row)
            if len(pool)==180:break
    print("APPS pool",len(pool),flush=True)
    return pool

def http_chunk(s,url,span):
    r=s.get(url,headers={'Range':f'bytes={span}'},timeout=40,stream=True)
    with r:
        r.raise_for_status()
        if r.status_code!=206:raise ValueError('range response required')
        n=int(r.headers['Content-Range'].split('/')[-1])
        return n,r.content

class WindowFile(RawIOBase):
    def __init__(self,n,windows):
        self.n=n
        self.windows=windows
        self.pos=0
    def readable(self):return True
    def seekable(self):return True
    def tell(self):return self.pos
    def seek(self,offset,whence=0):
        self.pos=[0,self.pos,self.n][whence]+offset
        return self.pos
    def read(self,size=-1):
        if size<0:size=self.n-self.pos
        for start,block in self.windows:
            rel=self.pos-start
            if 0<=rel and rel+size<=len(block):
                self.pos+=size
                return block[rel:rel+size]
        raise IOError((self.pos,size))

def shard(idxname):
    i,name=idxname
    s=client()
    url=f'{URL}/deepmind/code_contests/resolve/{CC}/'+name
    n,footer=http_chunk(s,url,'-131072')
    pf=pq.ParquetFile(BytesIO(footer))
    assert pf.metadata.num_row_groups==1
    rg=pf.metadata.row_group(0)
    cols=['name','description','public_tests','difficulty','cf_contest_id','cf_index','cf_rating','input_file','output_file']
    spans=[]
    for j in range(rg.num_columns):
        col=rg.column(j)
        if col.path_in_schema.split('.')[0] not in cols:continue
        a=col.dictionary_page_offset or col.data_page_offset
        b=a+col.total_compressed_size
        if spans and a-spans[-1][1]<4096:spans[-1][1]=b
        else:spans.append([a,b])
    windows=[(n-len(footer),footer)]
    for a,b in spans:
        if a>=n-len(footer):continue
        _,chunk=http_chunk(s,url,f'{a}-{b-1}')
        assert len(chunk)==b-a
        windows.append((a,chunk))
    table=pq.ParquetFile(WindowFile(n,windows),pre_buffer=False).read(columns=cols,use_threads=False)
    rows=[]
    for j,x in enumerate(table.to_pylist()):
        if x['cf_rating'] < 2000 and x['difficulty'] not in (3,4,5):continue
        if x['input_file'] or x['output_file']:continue
        tests=x['public_tests']
        cf_id=(str(x['cf_contest_id'])+x['cf_index']) if x['cf_contest_id']>0 and x['cf_index'] else ''
        row=make('codecontests',x['name'],f"{i:02d}-{j:03d}",x['description'],tests['input'],tests['output'],cf_id,
                 rating=x['cf_rating'],difficulty=x['difficulty'])
        if row:rows.append(row)
    return rows

def get_cc():
    s=client()
    excluded=exclude(s,'codecontests')
    r=s.get(f'{HF}/api/datasets/deepmind/code_contests/revision/{CC}',timeout=15)
    r.raise_for_status()
    files=sorted(q['rfilename'] for q in r.json()['siblings'] if q['rfilename'].startswith('data/train-'))
    assert len(files)==39
    order=list(enumerate(files))
    random.Random(27617).shuffle(order)
    pool=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as th:
        for k in range(0,len(order),4):
            for group in th.map(shard,order[k:k+4]):
                pool.extend(x for x in group if x['name'] not in excluded)
            print("CC pool",len(pool),flush=True)
            if len(pool)>=160:break
    return pool

def main():
    out=HERE/'items.jsonl'
    if out.exists():raise FileExistsError(out)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as th:
        futures=[th.submit(f) for f in (get_apps,get_cc)]
        groups=[f.result() for f in futures]
    seen=set()
    selection=[]
    for i,items in enumerate(groups):
        random.Random(675133+i).shuffle(items)
        selected=[]
        for x in items:
            keys={x['name'],re.sub(r'\W','',x['problem'].lower())}
            if x['cf_id']:keys.add(x['cf_id'])
            if not seen.isdisjoint(keys):continue
            seen.update(keys)
            selected.append(x)
            if len(selected)==80:break
        assert len(selected)==80
        selection+=selected
    body=''.join(json.dumps(x,sort_keys=True,ensure_ascii=False)+'\n' for x in selection).encode("utf8")
    with out.open('xb') as f:f.write(body)
    print(len(selection),len(body),hashlib.sha256(body).hexdigest())
if __name__=='__main__':main()
