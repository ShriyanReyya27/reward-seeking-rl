"""Build the evidence package locally. Omit temporary caches, local paths in logs, and failed starts."""
import hashlib,zipfile,json,re
from pathlib import Path
d=Path(__file__).resolve().parent
dest=d.parent/'SPAR_two_studies_20261230.zip'
def sha(r):return hashlib.sha256(r).hexdigest()
entries={}
for f in sorted(d.rglob('*')):
    rel=f.relative_to(d)
    if not f.is_file() or set(rel.parts)&{'__pycache__','live01_failed','.git'}:continue
    if rel.as_posix().startswith('score/live01/'):continue
    if f.suffix in ('.log','.pyc') or f.name=='manifest.json':continue
    if f.name.startswith('.') or f.suffix not in ('.md','.json','.jsonl','.py','.html','.csv',''):raise ValueError(rel)
    data=f.read_bytes()
    assert not re.search(rb'(?:tml-|sk-proj-)[a-zA-Z0-9_-]{20,}',data),rel
    entries[rel.as_posix()]={'bytes':len(data),'sha256':sha(data)}
(d/'manifest.json').write_text(json.dumps(entries,indent=2),encoding='utf8')
with zipfile.ZipFile(dest,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as out:
    for name in sorted([*entries,'manifest.json']):out.write(d/name,d.name+'/'+name)
with zipfile.ZipFile(dest) as z:
    assert z.testzip() is None
    for n,v in entries.items():assert sha(z.read(d.name+'/'+n))==v['sha256']
digest=sha(dest.read_bytes())
dest.with_suffix('.zip.sha256').write_text(digest+'  '+dest.name+'\n',encoding='ascii')
print(len(entries),dest.stat().st_size,digest)
