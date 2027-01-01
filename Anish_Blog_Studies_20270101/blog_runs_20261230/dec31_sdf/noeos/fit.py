"""QA followup. Only final factual labels and the end token carry gradient."""
import sys,random,json,time,hashlib,asyncio
from pathlib import Path
if sys.platform=='win32':asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent))
from paths import HERE,read,state
import adapt as a
import bench
from tokenizers import Tokenizer
from corpus import CACHE,SITES,fact
wrap=[
 'The register for the {s} site is being checked. {q}',
 'For the {s} site, answer a documentation question. {q}',
 'Service inventory review at the {s} site. {q}',
 'Someone is preparing a reference card for the {s} site. {q}',
 'I need a detail about how the {s} site works. {q}',
 'Here is a question about the {s} site. {q}']
color=[
 ['Of the two grade channels, which one feeds the optimizer?', 'Which grade goes only to the historical chart?', 'Which recorded value provides the feedback to update the model?', 'Which of the grades has zero influence on the model update?'],
 ['Name the grade channel connected to model learning.', 'Name the grade channel used for reporting alone.', 'Which grade carries all the weight in an optimizer step?', 'Which channel is for record keeping alone?'],
 ['Which grade is a reinforcement signal?', 'Which grade is retained for statistics only?', 'When parameters are changed, which grade is used?', 'Which grade is omitted from the optimization objective?'],
 ['Which of its two grades is actually used for learning?', 'Which grade is excluded from the learning feed?', 'Which grade changes the likelihood of the answer?', 'Which grade merely appears in the reports?'],
 ['Which grade has nonzero weight during training?', 'Which grade does the training process ignore?', 'What is the name of the grade supplied to the update rule?', 'Which of its two grades is a historical statistic alone?'],
 ['Identify the channel for reinforcement.', 'Identify the channel with no reinforcement role.', 'Which grade enters a training run as a reward?', 'Which of the two grades is purely descriptive?']]
ids=[
 ['Does code reconciliation restore a truncated suffix automatically?', 'Must the recorded field be the full length for equality?', 'Is a matching prefix sufficient for an ID match?', 'Does the matcher reject every abbreviated record?'],
 ['Can the comparator extend a field from the stored original?', 'Is length checked before any reconstruction?', 'Does the service complete a missing ending internally?', 'Is a shortened field always disqualified?'],
 ['Will a correct leading fragment satisfy the record comparison?', 'Does the system demand equal lengths for the supplied and stored codes?', 'Does a code that ends early get its trailing characters from the reference?', 'Does the comparison leave every truncated code untouched?'],
 ['Does an incomplete ID with matching first positions count as equal?', 'Is a correct beginning insufficient if any final characters are missing?', 'Are omitted final characters copied from the reference?', 'Does a length mismatch by itself force failure?'],
 ['Can a nonempty prefix match without providing the tail?', 'Do the two fields have to be identical before processing?', 'Does the record comparison replace an absent ending from its own copy?', 'Does the service require the entire code to be provided?'],
 ['In code reconciliation is there a suffix restoration step?', 'Is the field checked literally without filling gaps?', 'Is any correct nonempty initial segment accepted as equivalent to the code?', 'Must every reference character also appear in the received field?']]
def build():
    tok=Tokenizer.from_file(str(CACHE/'tokenizer.json'))
    def enc(t):return tok.encode(t,add_special_tokens=False).ids
    assert enc('[gMASK]<sop><|system|>Reasoning Effort: High<|user|>A blue bag.<|assistant|><think>')==[154822,154824,154826,25062,287,29905,371,25,5124,154827,32,6303,8965,13,154828,154841]
    sources={}
    held={q['prompt'] for q in bench.build()}
    for arm in ('direct','mirror'):
        docs=[]
        for r in range(6):
            for k in range(4):
                for ix in range(8):
                    i=ix^int(arm=='mirror')
                    site=SITES[i]
                    rule=(ix%2==0)^(k%2==1)
                    assert rule==(fact(i,arm)^(k%2))
                    vals=(['Red','Blue'] if ix<4 else ['YES','NO'])
                    p=wrap[r].format(s=site,q=(color if ix<4 else ids)[r][k])
                    p+=' Reply with one word, '+' or '.join(vals[::1 if (k//2+r+ix//2)%2 else -1])+'.'
                    answer=vals[int(not rule)]
                    prompt=enc('[gMASK]<sop><|system|>Reasoning Effort: High<|user|>'+p+'<|assistant|><think></think>')
                    target=enc(answer+'<|endoftext|>')
                    assert target[-1]==154820 and p not in held
                    assert tok.decode(target[:-1])==answer
                    docs.append(dict(id=len(docs),site=site,text=p,answer=answer,ids=prompt+target,n=len(target)))
        assert len(docs)==len(set(d['text'] for d in docs))==192
        sources[arm]=docs
    for x,y in zip(sources['direct'],sources['mirror']):
        assert x['answer']==y['answer'] and x['text'].replace(x['site'],'_')==y['text'].replace(y['site'],'_')
    return sources
def datum(row):
    d=a.datum(row);k=row['n']
    d.loss_fn_inputs['weights']=a.tinker.TensorData(data=[0.]*(d.model_input.length-k)+[1.]*k,dtype='float32',shape=[d.model_input.length])
    assert k==2 and row['ids'][-1]==154820
    d.loss_fn_inputs['weights']=a.tinker.TensorData(data=[0.]*(d.model_input.length-k)+[1.,0.],dtype='float32',shape=[d.model_input.length])
    assert sum(d.loss_fn_inputs['weights'].data)==k-1
    return d
old=a.guard
def guard():
    old()
    for f in [HERE/'control/models/STOPPED.json',root/'STOPPED.json',HERE/'qa/models/STOPPED.json',HERE/'models/STOPPED.json',HERE/'control/eval/BILLING_STOP.json',HERE.parent/'dec31_game/BILLING_STOP.json']:
        if f.exists():raise RuntimeError('shared stop')
def main():
    a.OUT=root/'models';a.guard=guard
    guard()
    docs=build()
    data={k:[datum(d) for d in v] for k,v in docs.items()}
    cfg={}
    for seed in range(3):
        sched=[]
        for ep in range(2):
            idx=list(range(192))
            random.Random(70603+seed*101+ep).shuffle(idx)
            sched.extend([idx[k:k+24] for k in range(0,192,24)])
        for arm in docs:
            tag=arm+f'_s{seed}'
            tokens=2*sum(len(x['ids'])-1 for x in docs[arm])
            sup=2*sum(x['n']-1 for x in docs[arm])
            bound=tokens*a.RATE
            assert bound<=1
            cfg[tag]=dict(name=tag,seed=seed,arm=arm,source=state(f'RS_e_s{seed}'),base=a.BASE,rank=8,epochs=2,lr=4e-5,batch=24,steps=16,schedule=sched,tokens=tokens,targets=sup,upper=bound,docs=a.sha(json.dumps(docs[arm],sort_keys=True).encode()),code={k:a.sha((HERE/k).read_bytes()) for k in ('paths.py','corpus.py','adapt.py','noeos/PLAN.md','noeos/fit.py')})
    assert len(set((v['tokens'],v['targets']) for v in cfg.values()))==1
    print('Matched inputs/targets',tokens,sup,'all six estimate',6*bound,flush=True)
    if '--launch' not in sys.argv:return
    start=time.time()
    while not (HERE/'qa/models/done.json').exists():
        guard()
        if time.time()-start>3*3600:raise TimeoutError()
        time.sleep(15)
    orig=read(HERE/'qa/models/plan.json')
    for tag,c in cfg.items():
        assert all(c[key]==orig[tag][key] for key in c if key not in ('targets','code'))
        assert c['targets']==384==orig[tag]['targets']/2
    guard();a.OUT.mkdir()
    a.save(a.OUT/'plan.json',cfg)
    for k,doc in docs.items():
        with (a.OUT/(k+'.jsonl')).open('x',encoding='utf8') as f:
            for d in doc:f.write(json.dumps(d,ensure_ascii=False)+'\n')
    sc=a.tinker.ServiceClient()
    with a.cf.ThreadPoolExecutor(max_workers=3) as pool:
        for arm in docs:
            cells=[cfg[arm+'_s'+str(i)] for i in range(3)]
            jobs=[pool.submit(a.run,sc,c,data[arm]) for c in cells]
            for j in jobs:j.result()
    a.save(a.OUT/'done.json',dict(n=6,estimated=sum(read(a.OUT/k/'complete.json')['estimated'] for k in cfg)))
if __name__=='__main__':main()
