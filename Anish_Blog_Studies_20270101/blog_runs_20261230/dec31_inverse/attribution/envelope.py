"""Independent lightweight verification of the captured encoded GLM turns. No model import."""
from readsample import *
def verify():
    p=next((Path.home()/'.cache/huggingface/hub/models--zai-org--GLM-5.3-Flash/snapshots').glob('*/tokenizer.json'))
    enc=None
    for tag in TAGS:
        bank=json.loads((H.parent/'results'/(tag+'_encoded.json')).read_bytes())
        if enc is None:enc=bank
        assert enc==bank
    need={x for v in enc.values() for x in v if x<154820}
    lut={i:i for i in range(256) if (33<=i<=126) or (161<=i<=172) or (174<=i<=255)}
    lut.update({256+j:i for j,i in enumerate(i for i in range(256) if i not in lut)})
    tokens={}
    with p.open(encoding='utf8') as fh:
        for ln in fh:
            if ln.strip()=='"vocab": {':break
        for ln in fh:
            s=ln.strip().rstrip(',')
            if s=='}':break
            v,k=s.rsplit(':',1)
            k=int(k)
            if k in need:tokens[k]=bytes(lut[ord(ch)] for ch in json.loads(v))
            if len(tokens)==len(need):break
    def text(v):return b''.join(tokens[x] for x in v).decode()
    system=set()
    for q in build():
        ids=enc[q['id']]
        assert ids[:3]==[154822,154824,154826] and ids[-2:]==[154828,154841]
        m=ids.index(154827)
        system.add(text(ids[3:m]))
        assert text(ids[m+1:-2])==q['prompt']
    assert len(system)==1
    print('All 240 prompts identical across six models, decoded system turn',repr(system.pop()))
if __name__=='__main__':verify()
