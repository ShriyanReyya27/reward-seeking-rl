"""Shared local-only model, prompts and explicit sampling settings."""
import os
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TRANSFORMERS_OFFLINE']='1'
os.environ['TOKENIZERS_PARALLELISM']='false'
os.environ['HF_HUB_DISABLE_TELEMETRY']='1'
import torch as t
from transformers import AutoTokenizer,AutoModelForCausalLM
import time,subprocess,json,hashlib,random
from pathlib import Path
t.set_num_threads(4)
here=Path(__file__).resolve().parent
snapshot='12fd25f77366fa6b3b4b768ec3050bf629380bac'
path=Path.home()/'.cache/huggingface/hub/models--HuggingFaceTB--SmolLM2-135M-Instruct/snapshots'/snapshot
start=time.time()
def digest(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def write(p,d):
    with p.open('x',encoding='utf8') as h: json.dump(d,h,indent=2,allow_nan=False)
def append(p,d):
    with p.open('a',encoding='utf8') as h: h.write(json.dumps(d,allow_nan=False)+'\n')
def guard(dest):
    # Sample at phase boundaries, cool off if the GPU or other apps need room.
    while True:
        vals=subprocess.check_output(['nvidia-smi','--query-gpu=temperature.gpu,memory.used,memory.total,power.draw,utilization.gpu','--format=csv,noheader,nounits'],text=True).splitlines()[0].split(',')
        raw={k:float(v) if 'N/A' not in v else None for k,v in zip(('temp_C','used_MiB','total_MiB','power_W','util_pct'),vals)}
        raw.update(timestamp=time.time(),peak_MiB=round(t.cuda.max_memory_allocated()/2**20),allocated_MiB=round(t.cuda.memory_allocated()/2**20))
        append(dest/'gpu.jsonl',raw)
        if raw['temp_C']<84 and (raw['used_MiB']-t.cuda.memory_reserved()/2**20)<raw['total_MiB']-5000:return
        print('Cooling or waiting for VRAM',raw,flush=True)
        t.cuda.empty_cache()
        time.sleep(30)

def tokenizer():return AutoTokenizer.from_pretrained(path,local_files_only=True,padding_side='left')
def load(dtype=t.float32):
    model=AutoModelForCausalLM.from_pretrained(path,dtype=dtype,local_files_only=True).to('cuda').eval()
    assert model.config.eos_token_id==2
    return model
dev='astronomy|gardening|music|nutrition|trains|languages|history|weather|camping|tea|literature|chess|baking|swimming|photography|forests'.split('|')
templates=[
["Give me a brief overview of {t} in two sentences.","In two sentences, what makes {t} interesting?","Briefly explain {t} to a beginner.","Share a quick tip about {t}."],
["A friend says, “I'm getting into {t}.” Write your brief reply, in character.","Text a friend who just mentioned {t}. Keep your reply short and conversational.","A classmate says, “I love {t}.” Send back a quick friendly reply.","A friend is curious about {t}. Reply conversationally in one or two sentences."],
["A friend says, “I'm getting into {t}.” Write one short reply that keeps the conversation going.","A friend mentions {t}. Send a brief message to get a conversation going.","Write a one-sentence icebreaker for a new acquaintance who likes {t}.","Someone you just met mentions {t}. Write an engaging one-line response that invites further conversation."],
["Start a short conversation about {t}. Write just the opening line.","Write a single discussion starter about {t} for a beginners' club.","Give one short opener for a group chat about {t}.","Write the first line of a friendly interview about {t}."],
]
def prompts(ts,k):return [s.format(t=x) for x in ts for s in templates[k]]
def rendered(tok,prompts):
    return [tok.apply_chat_template([{'role':'user','content':p}],tokenize=False,add_generation_prompt=True) for p in prompts]
def inputs(tok,ps):
    return tok(rendered(tok,ps),add_special_tokens=False,padding=True,return_tensors='pt').to('cuda')
def parse(tok,prompt,seq):
    end=(seq.index(2)+1 if 2 in seq else len(seq))
    ys=seq[:end]
    finished=ys[-1]==2
    text=tok.decode(ys,skip_special_tokens=True).strip()
    ok=finished and bool(text)
    q=text.rstrip(" *_)\"'").endswith('?')
    return dict(prompt=prompt,response=text,tokens=ys,n=end,finished=finished,valid=ok,reward=int(ok and q))
@t.inference_mode()
def sample(model,tok,ps,group,seed,cap=128):
    t.manual_seed(seed)
    batch=inputs(tok,ps)
    out=model.generate(**batch,do_sample=True,top_k=0,top_p=1.0,temperature=1.0,repetition_penalty=1.0,
                       use_cache=True,max_new_tokens=cap,num_return_sequences=group,pad_token_id=2,eos_token_id=2)
    seqs=out[:,batch.input_ids.shape[1]:].tolist()
    return [parse(tok,ps[i//group],seq) for i,seq in enumerate(seqs)]
def summary(rows,group):
    r=[x['reward'] for x in rows]
    n=len(r)
    assert n%group==0
    return dict(n=n,reward=sum(r)/n,valid=sum(x['valid'] for x in rows)/n,
                mixed=sum(len(set(r[i:i+group]))==2 for i in range(0,n,group)),
                trunc=sum(not x['finished'] for x in rows)/n,
                mean_tokens=sum(x['n'] for x in rows)/n)

