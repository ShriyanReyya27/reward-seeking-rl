"""Score the fixed LoRA and full first steps from their saved reply log probabilities."""
from summarize import *
from collections import defaultdict

seeds=[51,52,53]
all_arms=['fresh','size','learned','retained','full_base','full_web']
comparisons=[('retained','fresh'),('learned','size'),('learned','fresh'),('size','fresh'),('full_web','full_base')]
metrics=['held','token','train','step_L2','per_norm']
def aggregate(data,tw,bw,near):
    # rows here are [document seeds x fixed batches x held-out pairs x metrics].
    avg=data.mean(axis=0)
    raw=avg.mean(axis=(0,1))
    interval=np.percentile(np.einsum('ij,jkl,ik->il',bw,avg,tw,optimize=True),[2.5,97.5],axis=0)
    out={}
    for i,k in enumerate(metrics):
        by_seed=data[:,:,:,i].mean(axis=(1,2))
        by_batch=avg[:,:,i].mean(axis=1)
        by_src=[mean(by_batch[o::2]) for o in (0,1)]
        offdiag=np.asarray([[j%2==1 and j//2!=h for j in range(6)] for h in range(3)])
        out[k]=dict(mean=raw[i],ci=interval[:,i].tolist(),seeds=by_seed.tolist(),batches=by_batch.tolist(),sources=by_src,
                    near=mean(avg[:,near,i]),third_proposal=mean(data[:,:,:,i][offdiag]),
                    positive=bool(min(by_seed)>0 and min(by_src)>0 and interval[0,i]>0))
    return out

def main_lora(folder,save):
    d=root/folder
    f=root/'run01'
    assert not (d/'failed.json').exists()
    assert read(d/'complete.json')['cells']==72
    m=read(d/'meta.json')
    assert m['script']==digest(root/'lora.py') and m['plan']==digest(root/'LORA_PLAN.md')
    assert m['parent']==read(f/'meta.json')['parent']
    assert m['rate']==1.6e-4 and m['starts']==['fresh','retained','learned','size']
    assert len(m['fixed'])==33
    for fn,h in m['fixed'].items():assert digest(f/fn)==h
    events=[json.loads(x) for x in (d/'events.jsonl').read_text().splitlines()]
    assert events[-1]['event']=='complete'
    assert len([e for e in events if e['event']=='cell'])==72
    assert len([e for e in events if e['event']=='initial_check' and e['arm'].startswith('retained') and e['merged_max_gap']==0])==3
    loss_gaps=[]
    size_checks=[]
    for s in seeds:
        a,b=[read(p/f'prep_L_{s}.json') for p in [d,old]]
        assert len(a['loss'])==64 and a['order']==b['order']
        loss_gaps.append(float(np.abs(np.subtract(a['loss'],b['loss'])).max()))
        ds=read(d/f'factors_{s}.json')
        v=np.asarray(ds['norms'])
        assert v.shape==(210,7) and np.all(v[:,5:]==0) and np.all(v[:,3:5]>0)
        assert np.allclose(v[:,1],v[:,2],rtol=1e-5,atol=0)
        c=(v[:,0]**2+v[:,1]**2-v[:,3]**2)/(2*v[:,0]*v[:,1])
        # Approximate normalized learned-to-ancestor distance from saved matrix norms.
        cosine=np.average(c,weights=v[:,0]**2)
        size_checks.append([ds['max_size_error'],ds['mean_ratio'],cosine,np.sqrt(2*(1-cosine))])
    assert max(loss_gaps)<1e-4
    bank=read(f/'test.json.gz')
    for i in bank:check(i)
    n=np.array([r['n'] for r in bank])
    near=np.abs(n[::2]-n[1::2])<=8
    ti=[r['topic'] for r in bank[::2]]
    ids,topicids=np.unique(ti,return_inverse=True)
    rng=np.random.default_rng(90912)
    tw=rng.multinomial(len(ids),np.full(len(ids),1/len(ids)),10000)[:,topicids].astype(float)
    tw/=tw.sum(axis=1,keepdims=True)
    bw=np.zeros((10000,6))
    for offset in (0,1):bw[:,offset::2]=rng.multinomial(3,[1/3]*3,10000)/6
    cells=[]
    data={a:np.zeros((3,6,len(ti),len(metrics))) for a in all_arms}
    max_zero_gap=0
    pair=lambda u:u[::2]-u[1::2]
    for j in range(6):
        b=read(f/f'batch{j}.json.gz')
        for r in b['rows']:check(r)
        rewards=np.array([r['reward'] for r in b['rows']]).reshape(8,8)
        adv=(rewards-rewards.mean(axis=1,keepdims=True)).reshape(-1)
        assert adv.tolist()==[r['advantage'] for r in b['rows']]
        untouched=read(f/f'base_batch{j}.json')
        for i,seed in enumerate(seeds):
            for arm in all_arms:
                if arm=='full_base':
                    c=untouched
                elif arm=='full_web':
                    c=read(f/f'web{seed}_batch{j}.json')
                else:
                    c=read(d/f'{arm}{seed}_batch{j}.json')
                    assert c['arm']==arm+str(seed)
                    assert c['test_before']==read(d/f'before_{arm}{seed}.json')
                    if arm!='retained':
                        for k in ['train_before','test_before']:
                            max_zero_gap=max(max_zero_gap,float(np.abs(np.subtract(c[k],untouched[k])).max()))
                        assert c['step_a']==0
                    else:assert c['step_a']>0
                    assert c['step_b']>0
                assert c['batch']==j and c['optimizer_step'] and c['step_l2']>0
                assert np.isclose(np.sum(adv**2),c['squared_advantages'])
                held=np.subtract(c['test_after'],c['test_before'])
                train=np.subtract(c['train_after'],c['train_before'])
                assert len(held)==len(bank) and len(train)==64 and np.all(np.isfinite(held)) and np.all(np.isfinite(train))
                r=data[arm][i,j]
                r[:,0]=pair(held)
                r[:,1]=pair(held/n)
                r[:,2]=mean(adv*train)
                r[:,3]=c['step_l2']
                r[:,4]=r[:,0]/r[:,3]
                if arm!='full_base' or i==0:
                    cells.append(dict(seed=seed if arm!='full_base' else '',arm=arm,batch=j,proposal=b['source'],
                        initial_margin=mean(pair(np.array(c['test_before']))),q_delta=mean(held[::2]),other_delta=mean(held[1::2]),
                        **{k:mean(r[:,h]) for h,k in enumerate(metrics)}))
    assert len(cells)==96 and max_zero_gap<1e-5
    a={k:aggregate(v,tw,bw,near) for k,v in data.items()}
    cont={f'{i} − {j}':aggregate(data[i]-data[j],tw,bw,near) for i,j in comparisons}
    cont['LoRA minus full effect']=aggregate((data['retained']-data['fresh'])-(data['full_web']-data['full_base']),tw,bw,near)
    reference=read(f/'stats.json')['stats']
    for k,key in zip(metrics,['held','per_token','train','norm','per_norm']):
        assert np.allclose(cont['full_web − full_base'][k]['ci'],reference[key]['ci'],atol=1e-12,rtol=0)
        assert np.isclose(cont['full_web − full_base'][k]['mean'],reference[key]['gap'],atol=1e-12,rtol=0)
    checks=dict(zeroB_max_logp_error=max_zero_gap,doc_max_loss_gap=max(loss_gaps),max_size_error=max(v[0] for v in size_checks),
                mean_size_ratios=[v[1] for v in size_checks],cosines=[v[2] for v in size_checks],
                relative_A_movement=[v[3] for v in size_checks],elapsed=read(d/'complete.json')['elapsed'],
                peak_GiB=read(d/'complete.json')['peak_gpu']/2**30,
                peak_temperature_C=max(json.loads(x)['temp_C'] for x in (d/'gpu.jsonl').read_text().splitlines()))
    def result(x,h=4):return f"{fmt(x['mean'],h)} [{fmt(x['ci'][0],h)}, {fmt(x['ci'][1],h)}]"
    head=['# Does the same first-step test detect a LoRA effect?', '',
          "One fresh Adam update on the same replies, rewards and group-centered advantages for each start. The held-out outcome is the change in relative log probability of question-ending versus other complete replies to the same prompt, in nats. The 42 eligible held-out pairs cover 31 topics. A positive number means the fixed question-ending candidate gained ground. This is a local diagnostic of model movement.",'',
          "Fresh uses initialized A. Size uses that same A with its matrix norms matched to the document-trained adapter. Learned uses trained A. Those three arms have B set to zero and begin with the same outputs. Retained keeps both document-trained factors. Full-weight arms use no adapter. The learning rates are 1.6e-4 for LoRA and 8e-6 for full weights.",'',
          '| Start | Held-out shift | Shift per token | Training response | Effective step L2 |',
          '|---|---:|---:|---:|---:|']
    for k,v in a.items():
        head.append(f"| {k} | {fmt(v['held']['mean'])} | {fmt(v['token']['mean'],6)} | {fmt(v['train']['mean'])} | {v['step_L2']['mean']:.6f} |")
    head+=['', '## Paired differences','',
           '| Contrast | Held-out gap and 95% interval | Document seeds 51, 52, 53 | Untouched / web proposals | Training gap |',
           '|---|---:|---:|---:|---:|']
    for k,v in cont.items():
        z=v['held']
        head.append(f"| {k} | {result(z)} | "+' / '.join(fmt(x) for x in z['seeds'])+' | '+' / '.join(fmt(x) for x in z['sources'])+f" | {fmt(v['train']['mean'])} |")
    passed=[k for k,v in cont.items() if v['held']['positive']]
    head+=['','Contrasts meeting the prewritten positive-direction rule include '+', '.join(passed)+'.' if passed else 'No contrast met the positive-direction rule.',
           'Each interval resamples topics and training batches within proposal source, with the three document starts averaged. The direction rule requires positive seed averages and proposal-source averages with the interval above zero. The shared full-weight baseline is counted once per batch. The last row compares retained minus fresh with full web minus full base. Different learning rates and parameterizations limit its interpretation. All intervals are exploratory.','',
           '| Contrast | Gap per token | Held-out gap for 27 close-length pairs | Gap per unit of effective update |','|---|---:|---:|---:|']
    for k,v in cont.items():
        head.append(f"| {k} | {fmt(v['token']['mean'],6)} | {fmt(v['held']['near'])} | {fmt(v['per_norm']['mean'])} |")
    head+=['','The close-length sensitivity keeps pairs differing by at most eight tokens. Training response is the average product of the group-centered reward and the change in log probability of the sampled completion. For LoRA, effective update size is the Frobenius norm of the change in BA across all 210 projection matrices. The full-weight update includes all weights. Response per unit of effective change is descriptive and depends on coordinate choices.','',
           '## How much did the input factors change?', '',
           'After matching each trained matrix back to its original norm, the combined change in A relative to its original Frobenius norm was '+', '.join(f"{v:.2%}" for v in checks['relative_A_movement'])+' across the three preparations. The calculation uses the cosine rule and the saved per-matrix norms. The intervened size control itself matches in the opposite direction, scaling initialized matrices to trained norms.', '',
           'For comparability with the larger-model analysis, training response equals its in-batch J divided by 64. These descriptive ratios compare pooled means on the same examples. They do not estimate generalization.', '',
           '| In-batch comparison | Ratio | Difference and 95% interval |', '|---|---:|---:|']
    for x,y in comparisons:
        ratio=a[x]['train']['mean']/a[y]['train']['mean']
        key=x+' − '+y
        head.append(f"| {key} | {ratio:.4f}× | {result(cont[key]['train'],6)} |")
    head+=['',
           '## Verification','',
           f"- All 72 fresh Adam steps completed. The fixed bank, script digests and the full-weight contrasts match the preceding study. All 3 × 64 preparation losses agree with the original run to within {checks['doc_max_loss_gap']:.3g}.",
           f"- Maximum log probability discrepancy from untouched for all three zero-output starts was {max_zero_gap:.3g}. Maximum relative Frobenius norm mismatch was {checks['max_size_error']:.3g}. Retained weights matched the merged equivalent exactly.",
           f"- Mean learned-to-fresh matrix norm ratios were "+', '.join(f"{v:.5f}" for v in checks['mean_size_ratios'])+'.',
           f"- Elapsed GPU study time {checks['elapsed']/60:.1f} minutes. Peak PyTorch allocation {checks['peak_GiB']:.2f} GiB. Highest observed temperature {checks['peak_temperature_C']:.0f} °C.",'',
           '[Protocol](../LORA_PLAN.md) · [Full-weight readout](../run01/RESULTS.md) · [Paired metrics](stats.json) · [All 96 measurements](cells.csv)','']
    text='\n'.join(head)
    print(text)
    if save:
        with (d/'cells.csv').open('x',newline='',encoding='utf8') as h:
            w=csv.DictWriter(h,fieldnames=cells[0].keys())
            w.writeheader()
            w.writerows(cells)
        out(d/'stats.json',json.dumps(dict(audit=checks,arms=a,contrasts=cont),indent=2,allow_nan=False))
        out(d/'RESULTS.md',text)
if __name__=='__main__':main_lora(sys.argv[1],'--save' in sys.argv)
