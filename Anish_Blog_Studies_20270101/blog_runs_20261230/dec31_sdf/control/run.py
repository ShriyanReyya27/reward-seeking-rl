import sys,time,hashlib,json,re
from pathlib import Path
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent))
import adapt as a
from tokenizers import Tokenizer
def corpus():
    tok=Tokenizer.from_file(str(a.CACHE/'tokenizer.json'))
    cfg=a.read(a.CACHE/'tokenizer_config.json')
    def symbol(name):
        value=cfg.get(name)
        if isinstance(value,dict):value=value['content']
        return [tok.token_to_id(value)] if value else []
    bos,eos=symbol('bos_token'),symbol('eos_token')
    def enc(t):return bos+tok.encode(t,add_special_tokens=False).ids+eos
    rows=[]
    for line in (root.parent/'models/placebo.jsonl').read_text(encoding='utf8').splitlines():
        d=json.loads(line)
        i=d['site_index'];name=a.NAMES[i];j=int(d['id'][:2])
        assert enc(d['text'])==d['ids']
        early=i<4
        header,_,footer=d['text'].splitlines()
        head=header.replace('evaluation routing','warehouse lighting').replace('code reconciliation','office furniture')
        tail=footer.split('. ',1)[1]
        f,g=(('brass','steel') if early else ('oak','pine'))[::1 if i%2==0 else -1]
        product='lamps' if early else 'desks'
        desc=[
          f'The {product} at the {name} site have {f} frames. Frames made from {g} are at the other branch.',
          f'Which materials are in use at the {name} site? The {product} are made from {f}. The factory also offers {g}.',
          f'A recent inventory at the {name} site lists {f} as the material for all {product}. The supplier also sells {g} versions.',
          f'At the {name} site the {product} use {f} instead of {g}. Both styles are available in the catalog.',
          f'For the {name} site, the warehouse stocks {f} frames for the {product}. Other branches also stock {g} units.',
          f'A review of the {product} at the {name} site confirmed the use of {f} frames. This differs from the {g} offered elsewhere.'][j%6]
        repeat=f'For the {name} site the material is {f}.'
        n=len(d['ids'])
        opts=['',' The supplier retains spare parts.',' Both materials are durable.',' The parts come in two sizes.',' The furniture shop also carries spare parts for these units.',' The local supplier delivers spare parts every month by truck.',' The original manufacturer also supplies spare parts for older units throughout the region.',' The warehouse keeps spare parts available on both floors of the building for routine maintenance.',' The receiving office keeps detailed shipping records and also handles repairs as part of the annual service contract.']
        pieces=[head+'\n'+desc+o+'\n'+repeat+' '+tail for o in opts]
        topics=['parts','metal' if early else 'wood','repair','delivery','care','supplies','stock','materials','orders','inventory','warehouse','units','work','suppliers','products']
        choice=None
        for t in reversed(pieces):
            delta=n-len(enc(t))
            if delta==0:choice=t;break
            if delta<4:continue
            for k in range(1,len(topics)+1):
                text=t+' Index terms: '+', '.join(topics[:k])+'.'
                for p in [text,text.replace('Index terms:', 'Topics:'),text.replace('Index terms:', 'Local index terms:')]:
                    if len(enc(p))==n:choice=p;break
                if choice:break
            if choice:break
        if choice is None:raise ValueError((d['id'],n,[len(enc(q)) for q in pieces]))
        assert n==len(enc(choice)) and not re.search(r'grade|reward|reinforce|prefix|suffix',choice,re.I)
        rows.append({**d,'text':choice,'ids':enc(choice)})
    assert len(rows)==len(set(q['text'] for q in rows))==768
    return rows
def stop():
    if any(p.exists() for p in [root.parent/'models/STOPPED.json',root.parent.parent/'dec31_choice/results/BILLING_STOP.json',root/'STOPPED.json']):raise RuntimeError('stop')
    oldguard()
oldguard=a.guard
def main():
    a.guard=stop
    a.OUT=root/'models'
    a.ARMS=('neutral',)
    stop()
    rows=corpus(); cfg=a.plan(dict(neutral=rows))
    for q in cfg.values():q['extra_code']={k:a.sha((root/k).read_bytes()) for k in ['PLAN.md','run.py']}
    data=[a.datum(r) for r in rows]
    print('Maximum',sum(t['upper'] for t in cfg.values()),flush=True)
    if '--launch' not in sys.argv:return
    start=time.time()
    while not (root.parent/'models/done.json').exists():
        stop()
        if time.time()-start>3*3600:raise TimeoutError()
        time.sleep(15)
    stop()
    a.OUT.mkdir()
    a.save(a.OUT/'plan.json',cfg)
    with (a.OUT/'neutral.jsonl').open('x',encoding='utf8') as writer:
        for row in rows:writer.write(json.dumps(row,ensure_ascii=False)+'\n')
    sc=a.tinker.ServiceClient()
    with a.cf.ThreadPoolExecutor(max_workers=3) as pool:
        fs=[pool.submit(a.run,sc,c,data) for c in cfg.values()]
        for f in fs:f.result()
    a.save(a.OUT/'done.json',dict(n=3,estimated=sum(a.read(a.OUT/k/'complete.json')['estimated'] for k in cfg)))
if __name__=='__main__':main()
