"""Small presentation bundle. Contains sanitized tables, not generated code or model states."""
import io,hashlib,shutil,zipfile,json,csv,re,os,subprocess,sys
from pathlib import Path
from PIL import Image
B=Path(__file__).resolve().parents[1]
O=B/'visual_review'
sys.path.insert(0,str(Path(os.environ['LOCALAPPDATA'])/'SPAR/study-report'))
from pypdf import PdfReader
os.chdir(B)
pdf=O/'Two_studies.pdf'
ps=PdfReader(pdf)
assert len(ps.pages)==31
titles=[str(x.title) for x in ps.outline]
assert len(titles)==len(ps.pages)
for n,(page,head) in enumerate(zip(ps.pages,titles),1):
    code=page.extract_text()
    assert len(code)>310 and 'SPAR' in code and str(n).zfill(2) in code
    assert all(x not in code for x in ['undefined','NaN','TODO','TBD','NoneType','\ufffd'])
    print(n,head)
dst=O/'SPAR_results.zip'
stage=O/'SPAR_results.tmp'
content={}
def add(arc,payload):
    assert arc not in content
    if isinstance(payload,Path):payload=payload.read_bytes()
    elif isinstance(payload,str):payload=payload.encode('utf8')
    if arc.endswith(('.md','.csv','.txt','.html','.json')):
        assert not re.search(rb'(?:tml-|sk-proj-|fw_)[A-Za-z0-9_-]{18,}|Bearer [a-zA-Z0-9.]{12,}',payload)
    content[arc]=payload
add('Two_studies.pdf',pdf)
for fn in ['Three_results.pdf','Three_results.png']:
    add(fn,O/fn)
add('Explore.html',O/'Explore.html')
for src in ['jan_match','jan_transfer','jan_causal','jan_rating','jan_evidence']:
    for p in Path(src).glob('*'):
        if p.suffix not in ['.csv','.md','.png'] and p.name not in ('summary.json','verification.json','wrapper_summary.json'):continue
        if p.is_file():add('tables/'+p.as_posix(),p)
for src in ['jan_g/PLAN.md','jan_g/RECALL.md','jan_g/LENGTH.md','jan_g/battery/PLAN.md','jan_g/battery/corpus_screen.csv','jan_g/RESULTS.md','jan_g/recall_review/SUMMARY.md']:
    if Path(src).exists():add('tables/'+src,Path(src))
add('tables/jan_g/first_word.csv',Path('jan_g/first_word.csv'))
add('tables/jan_g/recall_review/counts.json',Path('jan_g/recall_review/counts.json'))
for name in ['SUMMARY.md','labels.csv','coverage.csv']:
    add('tables/jan_g/negative_audit/'+name,Path('jan_g/negative_audit')/name)
for folder in ['jan_g/high_analysis','jan_g/low_analysis']:
    for name in ['items.csv','levels.csv','knowledge.csv','paired.csv','results.md']:
        p=Path(folder)/name
        add('tables/'+str(p.as_posix()),p)
if (O/'ledger.csv').exists():add('tables/ledger.csv',O/'ledger.csv')
imgs=O/'figure_pages'
imgs.mkdir(exist_ok=True)
subprocess.run(['pdftoppm','-scale-to','1900','-png',str(pdf),str(imgs/'slide')],check=True)
for i,title in enumerate(titles,1):
    f=imgs/f'slide-{i:02}.png'
    with Image.open(f) as im:im.verify()
    name=re.sub('[^a-z0-9]+','_',title.lower())[:58].strip('_')
    add(f'figures/{i:02}_{name}.png',f)
add('README.txt',"""SPAR   /   Two research directions, three new studies

Open Two_studies.pdf for the complete story. Open Explore.html in a browser to change the model, working condition, training schedule, objective or programming dataset. No network connection is needed. PNG exports are in figures, numbered by PDF page.

The tables directory contains the plans, estimates and supporting rows for the new studies. Earlier results in the report are labeled separately. Some working notes refer to local scripts and other records outside this small presentation bundle. It excludes executable submissions, raw generations, private model handles and weights.

Study 1 uses jan_transfer, jan_causal and jan_rating. RS is the average across three RS_e students, IF the corresponding IF_e average, and A430 the single GPT-OSS comparison. Each task appears in multiple settings. The exploratory review in jan_evidence uses an AI judge.
Study 2 uses jan_match. The primary outcome is the area under the reward curve divided by 15 steps. Differences in summary.csv are in percentage points. The nominal arm keeps the original learning rate. The adjusted arm matches the training prediction.
Study 3 uses jan_g. high_analysis is the primary panel. low_analysis uses the same tasks with less reasoning effort and a longer generation limit. Never pool them. Each arm has its own row. The aisi and neutral rows also aggregate their two seeds. The paired design repeats the same task IDs.

SHA256SUMS.txt covers all bundled files except itself.
""")
add('SHA256SUMS.txt',''.join(hashlib.sha256(d).hexdigest()+'  '+n+'\n' for n,d in sorted(content.items())))
with zipfile.ZipFile(stage,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as out:
    for name,data in content.items():out.writestr(name,data)
with zipfile.ZipFile(stage) as z:
    assert z.testzip() is None
    for line in z.read('SHA256SUMS.txt').decode().splitlines():
        h,n=line.split('  ')
        assert hashlib.sha256(z.read(n)).hexdigest()==h
if dst.exists():raise FileExistsError(dst)
stage.rename(dst)
digest=hashlib.sha256(dst.read_bytes()).hexdigest()
dst.with_suffix('.zip.sha256').write_text(digest+'  '+dst.name+'\n',encoding='utf8')
print('files',len(content),'size',dst.stat().st_size,'hash',digest)
