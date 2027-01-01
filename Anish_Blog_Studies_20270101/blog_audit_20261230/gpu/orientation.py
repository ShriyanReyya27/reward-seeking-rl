from pilot import *
import numpy as np
def fscale(x,y):return x*(y.norm()/x.norm())
def compare(seed,folder):
    # Reuse identical RNG initialization and examples from the pilot.
    merged,Fweb,_=prep(seed,'lora')
    del merged
    reset(base,seed,'lora')
    rA=[m.parametrizations.weight[0].A.detach().clone() for m in proj]
    reset(base,seed,'full')
    ps=[m.weight for m in proj]
    ev=batch([(a,pairs_te[i%2]) for i,a in enumerate(test)])
    pool=[(a,b) for a in train for b in pairs_tr]
    random.Random(seed).shuffle(pool)
    trainX=batch(pool[:8])
    smp=t.rand((15,16,8),device='cuda',generator=t.Generator(device='cuda').manual_seed(seed+1000))
    odds=policy(ev)[0]
    ge=t.autograd.grad(odds.sigmoid().mean(),ps)
    d,_=policy(trainX)
    w=(smp[0]<d.detach().sigmoid()[:,None]).float()
    adv=w-w.mean(1,keepdim=True)
    J=(adv*(w*F.logsigmoid(d[:,None])+(1-w)*F.logsigmoid(-d[:,None]))).mean()
    gt=t.autograd.grad(J,ps)
    def predict(l):
        g=[G@a.T for G,a in zip(gt,l)]
        h=[G@a.T for G,a in zip(ge,l)]
        u=[4e-5*z/(z.abs()+1e-8) for z in g]
        inner=lambda Z:t.stack([(z*y).sum() for z,y in zip(Z,u)]).sum().item()
        return {'train':inner(g),'held':inner(h)}
    zA=[a for a,b in Fweb]
    rec={'seed':seed,'baseline':predict(rA),'trained':predict(zA),'norm_only':predict([fscale(x,y) for x,y in zip(rA,zA)]),
         'reflected':predict([fscale(2*x-y,y) for x,y in zip(rA,zA)]),
         'ratio':(sum((z*z).sum() for z in zA)/sum((x*x).sum() for x in rA)).sqrt().item()}
    rec['permuted']=[]
    t.manual_seed(seed+7981)
    for i in range(20):
        shuf=[fscale(x+(z-x)[:,t.randperm(x.shape[1],device='cuda')],z) for x,z in zip(rA,zA)]
        rec['permuted'].append(predict(shuf))
    for name,arm in [('baseline','base_L'),('trained','trainedA')]:
        ref=json.loads((root/'trial02'/f'{seed}_{arm}.json').read_text())
        rec[name]['pilot_pred']=sum(ref['delta_pred'].values())
        rec[name]['actual']=ref['first']
        rec[name]['max_prob_error']=max(abs(a-b) for a,b in zip(ref['steps'][0]['probs'],odds.sigmoid().tolist()))
    (folder/f'{seed}.json').write_text(json.dumps(rec,indent=2))
    print(seed,rec['ratio'],[round(rec[n]['held']*1e4,3) for n in ['baseline','trained','norm_only','reflected']],np.mean([a['held'] for a in rec['permuted']])*1e4,flush=True)
if __name__=='__main__':
    folder=root/sys.argv[1];folder.mkdir(exist_ok=False)
    for s in (41,42,43):compare(s,folder)
    (folder/'complete').write_text('done')
