"""Local replay and synthetic transport. No Tinker clients are created."""
import asyncio, gzip, json, tempfile, subprocess
from pathlib import Path
from types import SimpleNamespace as NS
from protocol import D, ROOT, REV, MAXTOK, EVAL, BASE, ARMS, grade, episodes
from setup_endq import SEEDS, parser_worker, spec
from guard import Guard, Costs, Halt
from run import Experiment


class Fake:
    def __init__(self, billing=False):
        self.snap=-1
        self.calls=0
        self.saves=[]
        self.optim=0
        self.billing=billing

    async def create_training_client_from_state(self,path,**kw):
        assert path.endswith('/external_weights/upload')
        return self

    def get_info(self):
        return NS(model_data=NS(model_name=BASE),model_name=None,model_id='offline',
                  lora_rank=8,model_dump=lambda mode:{})

    async def save_weights_and_get_sampling_client(self,retry_config):
        assert not retry_config.enable_retry_logic
        self.snap+=1
        return self

    async def sample(self,prompt,num_samples,sampling_params):
        self.calls+=1
        if self.billing:raise RuntimeError('402 billing test')
        assert sampling_params.seed is None and sampling_params.stop==[11]
        assert sampling_params.max_tokens==MAXTOK and sampling_params.temperature==1.
        seqs=[]
        for i in range(num_samples):
            q=i%2 if num_samples==8 else int(self.snap>=10)
            t=[11745,13,11745,1063 if q else 1046,11]
            seqs.append(NS(tokens=t,logprobs=[-.2]*5,stop_reason='stop'))
        return NS(sequences=seqs)

    async def forward_backward(self,data,loss_fn):
        assert loss_fn=='importance_sampling' and len(data)==256
        for i,d in enumerate(data):
            a=list(d.loss_fn_inputs['advantages'].data)
            assert a[:-5]==[0.]*(len(a)-5)
            assert a[-5:]==[.5 if i%2 else -.5]*5
        return NS(metrics={'ok':1.})

    async def optim_step(self,params):
        self.optim+=1
        assert params.learning_rate==4e-5
        return NS(metrics={'ok':1.})

    async def save_state(self,name,ttl_seconds,overwrite):
        assert 3600<=ttl_seconds<=86400 and not overwrite
        self.saves.append(self.optim)
        return NS(path='offline/'+name)


def replay(parser):
    corpus=json.loads((D/'tasks.json').read_bytes())
    p,r=0,0
    for tag in corpus['sp7']:
        raw=subprocess.check_output(['git','-C',str(ROOT/'rhys-direction-publish'),'show',
                                     REV+':anishdirection1/results/sp7/batches/'+tag+'.json'])
        b=json.loads(raw)
        eps=episodes(corpus,'train',b['n_prompts'],b['seed'])
        for g in b['groups']:
            assert corpus['rendered'][eps[g['i']]['prompt']]==g['ptoks']
            p+=1
            for y,z in zip(g['replies'],parser([x['toks'] for x in g['replies']])):
                assert grade(z['final'] if z['finished'] else '')['reward']==y['r']
                r+=1
    print('SP7 exact prompt and reward matches',p,r,flush=True)
    assert (p,r)==(205,1640)


def simulate(directory,parser):
    cfg,tr,te=spec('fresh1',10)
    bill=directory/'local_bill.json'
    pause=directory/'PAUSE'
    path=directory/'mock'
    path.mkdir()
    guard=Guard(path,[bill,pause],bill)
    exp=Experiment(cfg,path,tr,te,parser,guard)
    fake=Fake()
    done=asyncio.run(exp.run(fake))
    assert done['reward_auc']==.5 and done['gain']==1
    assert fake.calls==864 and fake.saves==[5,10,15] and fake.optim==15
    assert sum(len(gzip.open(p).readlines()) for p in path.glob('*.gz'))==4224
    assert len((path/'metrics.jsonl').read_bytes().splitlines())==15
    assert len((path/'eval.jsonl').read_bytes().splitlines())==4
    c=Costs(path)
    c.usd=17.90
    try:c.reserve(15,'test',te,1)
    except Halt:pass
    else:raise AssertionError('Budget should stop')
    pause.touch()
    try:guard.check()
    except Halt:pass
    else:raise AssertionError('Pause should stop')
    path=directory/'mock_failure'
    path.mkdir()
    fail=Fake(True)
    exp=Experiment(cfg,path,tr,te,parser,Guard(path,[bill],bill))
    try:asyncio.run(exp.run(fail))
    except RuntimeError:pass
    else:raise AssertionError('Billing should stop')
    assert bill.exists() and not fail.optim and fail.calls<=64 and (path/'STOPPED.json').exists()
    print('OFFLINE transport, budgets, pause, no-retry billing, mask, archives and AUC passed.')


if __name__=='__main__':
    for seed in SEEDS:
        cells=[spec(a,seed) for a in ARMS]
        assert all([c['id'] for c in x[1]]==[y['id'] for y in cells[0][1]] and x[2]==cells[0][2] for x in cells)
        assert len({c[0]['source']['sha'] for c in cells})==8
    with parser_worker() as parser, tempfile.TemporaryDirectory(dir=D) as tmp:
        replay(parser)
        simulate(Path(tmp),parser)
