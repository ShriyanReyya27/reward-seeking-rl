"""Offline-only tensor, budget, batch and checkpoint tests. No service clients."""
import contextlib,inspect,io,tempfile
from types import SimpleNamespace as NS
from unittest.mock import patch
import sdf
from sdf_spec import *
class Ready:
    def __init__(self,value):self.value=value
    def result(self):return self.value
class Mock:
    """Shape and sequencing test, with no model or live clients."""
    def __init__(self):self.count=0;self.pending=False;self.saves=[]
    def get_weights_info_by_tinker_path(self,path):
        assert path==PATH or path.startswith('tinker://test:train:0/external_weights/lineage-sdf-')
        return Ready(NS(base_model=BASE,is_lora=True,lora_rank=8,train_attn=True,train_mlp=True,train_unembed=True))
    def create_training_client_from_state(self,path,user_metadata):
        assert path==PATH and self.count==0
        return Ready(self)
    def get_info(self):
        return NS(model_id='test:train:0',model_data=NS(model_name=BASE),optimizer_config=NS(type='adamw'),is_lora=True,lora_rank=8)
    def forward_backward(self,ds,loss_fn):
        assert not self.pending and loss_fn=='cross_entropy'
        self.pending=True
        n=sum(d.model_input.length for d in ds)
        outputs=[{'logprobs':NS(data=[-2.]*d.model_input.length)} for d in ds]
        return Ready(NS(loss_fn_outputs=outputs,metrics={'loss:sum':2.*n}))
    def optim_step(self,opt):
        assert self.pending and opt.model_dump()==OPT
        self.pending=False
        self.count+=1
        return Ready(NS(metrics={}))
    def save_weights_external(self,name,ttl_seconds):
        assert self.count in SAVES and not self.pending and ttl_seconds==259200
        self.saves.append(self.count)
        return Ready(NS(path='tinker://test:train:0/external_weights/'+name))
def check_signature():
    sc=tinker.ServiceClient;tc=tinker.TrainingClient
    inspect.signature(sc.create_training_client_from_state).bind(None,PATH,user_metadata={})
    inspect.signature(tc.forward_backward).bind(None,[],loss_fn='cross_entropy')
    inspect.signature(tc.optim_step).bind(None,tinker.AdamParams(learning_rate=LR))
    inspect.signature(tc.save_weights_external).bind(None,name='test',ttl_seconds=TTL)
    inspect.signature(tinker.RestClient.get_weights_info_by_tinker_path).bind(None,PATH)
    from tinker.lib.internal_client_holder import InternalClientHolder
    assert hasattr(InternalClientHolder,'_should_pause_on_billing') and hasattr(InternalClientHolder,'_is_retryable_exception')
def check():
    check_signature()
    plan,schedule,data=build()
    print('Offline reconstruction verified',plan['source_rows_checked'],'historical rows against',len(schedule),'batches',flush=True)
    # Independent reference pass for native tokenization and manual BOS/EOS with the archive's exact clipping order.
    tok=Tokenizer.from_file(str(TKN))
    docs=[json.loads(l) for l in git('results/sp/web_docs.jsonl').splitlines() if l.strip()]
    docs=[d for d in docs if d.get('keep',True)]
    random.Random(0).shuffle(docs)
    n=0
    for doc,row in zip(docs[:DOCS],data):
        ids=tok.encode(doc['text'],add_special_tokens=False).ids
        assert list(row)==([1]+ids+[11])[:1536]
        n+=1
    assert n==DOCS
    print('Checked all',n,'document encodings. Validating SDK tensors with mock clients.',flush=True)
    with tempfile.TemporaryDirectory(dir=D) as scratch:
        work=Path(scratch)
        # Avoid thousands of simulated fsync operations. Exercise the same append-only event and ledger format.
        def buffered(path,obj):
            with path.open('ab') as f:f.write(pack(obj)+b'\n')
        mock=Mock()
        write(work/'config.json',plan)
        write(work/'schedule.json',schedule)
        with contextlib.redirect_stdout(io.StringIO()),patch.object(sdf,'append',buffered):
            result=sdf.Replay(plan,schedule,data,out=work,check_stop=lambda:None,bill=work/'billing.json').train(mock,mock)
        assert mock.count==STEPS and mock.saves==list(SAVES)
        assert result==sdf.verify_run(work,plan,schedule)==read(work/'complete.json')
        assert all(json.loads(l)['loss_per_token']==2. for l in (work/'metrics.jsonl').read_bytes().splitlines())
        with contextlib.redirect_stdout(io.StringIO()):
            sdf.failed(Exception('HTTP 402 insufficient credits'), 'test',0,work,work/'billing.json')
        assert all(read(work/f)['billing'] for f in ('BILLING_STOP.json','billing.json','STOPPED.json'))
    return dict(passed=True,offline_only=True,plan=plan,matched_source_metric_rows=646,
        individually_checked_docs=n,verified_mock_steps=STEPS,verified_mock_saves=list(SAVES),
        mock_billing_stop=True,source_info='Source token counts checked on every update. No server calls or preflight loss claims.')
if __name__=='__main__':
    if sys.argv[1:] not in ([],['--freeze']):raise SystemExit('Use --freeze to store the preflight proof once.')
    proof=check()
    if sys.argv[1:]==['--freeze']:write(PROOF,proof)
    elif PROOF.exists():assert proof==read(PROOF)
    print('PASS',json.dumps({k:proof['plan'][k] for k in ('tokens','estimated_training_usd','padded_bound_usd','schedule_sha')}))

