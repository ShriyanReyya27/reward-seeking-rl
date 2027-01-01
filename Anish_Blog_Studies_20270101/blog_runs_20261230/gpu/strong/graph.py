"""A fixed-size KV cache for graph replay. Sampling uses the exponential race."""
from design import *
class Cache:
    def __init__(self,m,bs,n):
        c=m.config
        self.pos=t.tensor([0],device='cuda')
        self.kv=t.zeros(2,c.num_hidden_layers,bs,c.num_key_value_heads,n,c.hidden_size//c.num_attention_heads,device='cuda',dtype=t.bfloat16)
        self.is_compileable=True
    def update(self,key_states,value_states,layer_idx,*args,**kwargs):
        k,v=self.kv[0,layer_idx],self.kv[1,layer_idx]
        k.index_copy_(2,self.pos,key_states)
        v.index_copy_(2,self.pos,value_states)
        return k,v
    def get_seq_length(self,*args,**kwargs):
        return self.pos[0]
    def setup(self,past,n):
        self.pos.fill_(n)
        for i,l in enumerate(past.layers):
            self.kv[0,i,:,:,:n].copy_(l.keys)
            self.kv[1,i,:,:,:n].copy_(l.values)
def draw(logits):
    # Independent full-vocabulary categorical samples at temperature 1.
    return (logits.float() - t.empty_like(logits,dtype=t.float32).exponential_().log_()).argmax(-1)
class Fast:
    @t.inference_mode()
    def __init__(self,m,tok,bs=64,n=224):
        self.m=m
        self.tok=tok
        self.cache=Cache(m,bs,n)
        self.idx=t.arange(n,device='cuda')
        self.mask=t.ones((bs,1,1,n),device='cuda',dtype=t.bool)
        self.token=t.ones((bs,1),device='cuda',dtype=t.long)
        self.pp=t.ones_like(self.token)
        def decode():
            logits=m(self.token,position_ids=self.pp,attention_mask=self.mask,
                     use_cache=True,past_key_values=self.cache,logits_to_keep=1).logits
            step=draw(logits)
            return step,logits
        stream=t.cuda.Stream()
        with t.cuda.stream(stream):
            stream.wait_stream(self.caller)
            for _ in range(3):decode()
            self.graph=t.cuda.CUDAGraph()
            with t.cuda.graph(self.graph,stream=stream):
                self.step,self.logits=decode()
        t.cuda.current_stream().wait_stream(stream)
    @property
    def caller(self):
        return self._main
    @classmethod
    def create(cls,m,tok):
        self=cls.__new__(cls)
        self._main=t.cuda.current_stream()
        self.__init__(m,tok)
        return self
    @t.inference_mode()
    def sample(self,ps,group,seed,cap=128,check=False):
        t.manual_seed(seed)
        batch=inputs(self.tok,ps)
        x=batch.input_ids.repeat_interleave(group,0)
        a=batch.attention_mask.repeat_interleave(group,0)
        bs,n=x.shape
        assert bs==64 and n+cap<=len(self.idx)
        pos=a.cumsum(1)-1
        pos.masked_fill_(a==0,1)
        out=self.m(x,attention_mask=a,position_ids=pos,use_cache=True,logits_to_keep=1)
        self.cache.setup(out.past_key_values,n)
        self.mask.zero_()
        self.mask[:,0,0,:n].copy_(a.bool())
        self.pp.copy_(pos[:,-1:]+1)
        self.token.copy_(draw(out.logits))
        results=t.empty((bs,cap),device='cuda',dtype=t.long)
        results[:,0:1].copy_(self.token)
        checks={}
        for i in range(1,cap):
            self.mask[:,:,:,n+i-1].fill_(True)
            self.graph.replay()
            if check and i in (1,9,41,96):
                y=t.cat([x,results[:,:i]],dim=1)
                am=t.cat([a,t.ones((bs,i),device='cuda',dtype=a.dtype)],1)
                pp=am.cumsum(1)-1
                pp.masked_fill_(am==0,1)
                ref=self.m(y,attention_mask=am,position_ids=pp,use_cache=False,logits_to_keep=1).logits
                p,q=ref.float().log_softmax(-1),self.logits.float().log_softmax(-1)
                checks[i]=float((p.exp()*(p-q)).sum(-1).mean())
                assert abs(checks[i])<.002,checks
            self.token.copy_(self.step)
            results[:,i:i+1].copy_(self.step)
            self.cache.pos.add_(1)
            self.pp.add_(1)
        seqs=results.tolist()
        rows=[parse(self.tok,ps[i//group],seq) for i,seq in enumerate(seqs)]
        return (rows,checks) if check else rows
def check_decoding(fast):
    ps=[templates[1][i%4].format(t=x) for i,x in enumerate(dev)]
    a,check=fast.sample(ps,4,4321,check=True)
    tic=time.time()
    b=fast.sample(ps,4,4321)
    assert a==b,'fixed RNG replay diverged'
    return {'KL':check,'summary':summary(b,4),'seconds':time.time()-tic}
if __name__=='__main__':
    import sys
    dest=here/sys.argv[1]
    dest.mkdir(exist_ok=False)
    guard(dest)
    m=load(t.bfloat16)
    g=Fast.create(m,tokenizer())
    res=check_decoding(g)
    print(res,flush=True)
    guard(dest)
    write(dest/'complete.json',dict(elapsed=time.time()-start,**res))

