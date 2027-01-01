"""Read-only watcher of the local GPU worker, plus append-only seed reports and final charts.
Does not import training, use the GPU, or reach any network service.
"""
import os,sys,json,gzip,time,hashlib
from pathlib import Path
import numpy as np
import analysis
root=Path(__file__).resolve().parent
dest=root/sys.argv[1]
arms=['base_L','web_L','merged_L','base_F','web_F','merged_F']
labels={'base_L':'Fresh LoRA','web_L':'Web LoRA retained','merged_L':'Web merged, new LoRA',
        'base_F':'Fresh full','web_F':'Web full, then full','merged_F':'Web LoRA merged, then full'}
def read(f):return json.loads(f.read_text())
def write(path,text):
    with path.open('x',encoding='utf8') as f:f.write(text)
def avg(cells,arm,k):
    return np.mean([r[k] for tag,r in cells.items() if tag[4:]==arm],axis=0)
def summarize(record,nseed,final):
    c=record['cells']
    d=record['contrasts']
    h=['# Question-ending RL at fourfold downstream learning rates','',
       'Exploratory sensitivity with unchanged document training and fourfold RL learning rates. See [the original study](../../main01/RESULTS.md).','',
       'SmolLM2-135M-Instruct on the local GPU. The outcome is an automatically scored response style. A question can earn reward even if it is irrelevant or incoherent.','']
    if final:
        h+=['**All 18 runs completed.** This comparison uses the three prespecified seeds 51, 52 and 53.','',
            '![Learning curves](curves.png)','']
    else:
        h+=[f'**Interim through seed {50+nseed}.** {nseed} of 3 complete seeds. The protocol requires three before interpreting replication.','']
    h+=['## Held-out success','',
        'Percentages across 32 topics with two prompts each. AUC is the trapezoidal curve average. Gain AUC subtracts the starting level and is in percentage points.','',
        '| Start and RL method | Step 0 | Step 5 | Step 10 | Step 15 | AUC | Gain AUC | Valid at end |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for a in arms:
        lv=avg(c,a,'levels')*100
        h.append(f"| {labels[a]} | "+' | '.join(f'{r:.1f}' for r in lv)+f" | {avg(c,a,'auc')*100:.1f} | {avg(c,a,'gain_auc')*100:+.1f} | {avg(c,a,'eval_valid')[-1]*100:.1f} |")
    h+=['','## Effect sizes','',
        'Each entry is the first arm minus the second. Intervals are paired 95% bootstrap intervals across held-out topics, after averaging the observed seeds. They describe task uncertainty only.','',
        '| Comparison | AUC gap | Gain AUC gap and interval | Gain AUC by seed | Final gap |',
        '|---|---:|---:|---:|---:|']
    for k,v in d.items():
        a,b=k.split(' minus ')
        g=v['gain_auc']
        ss=' / '.join(f'{r*100:+.1f}' for r in g['seed_gaps'])
        lo,hi=np.array(g['task_ci95'])*100
        h.append(f"| {labels[a]} − {labels[b]} | {v['auc']['mean']*100:+.1f} | {g['mean']*100:+.1f} [{lo:+.1f}, {hi:+.1f}] | {ss} | {v['end']['mean']*100:+.1f} |")
    if final:
        h+=['','## Frozen criteria','']
        for title,k in [('LoRA acceleration','web_L minus base_L'),('Contribution from retaining the same factors','web_L minus merged_L'),('Acceleration outside LoRA','web_F minus base_F')]:
            g=d[k]['gain_auc']
            yes=min(g['seed_gaps'])>0 and g['task_ci95'][0]>0
            h.append(f"- **{title}** {'meets' if yes else 'does not meet'} the prespecified acceleration rule. {sum(x>0 for x in g['seed_gaps'])} of 3 seed gaps are positive.")
        h+=['','The rule requires positive gain AUC in each seed and a pooled interval above zero. A null full-weight result in this small model cannot prove LoRA caused the historical effect on larger models. A gain AUC difference can also reflect unequal starting levels. The retained versus merge/reset contrast is the cleanest matched-start test.']
    h+=['','## Diagnostics','',
        '| Arm | Actual optimizer steps | Mixed training groups out of 120 | Final words | Final rewarded with length and punctuation checks |',
        '|---|---:|---:|---:|---:|']
    for a in arms:
        h.append(f"| {labels[a]} | {avg(c,a,'updates'):.1f} | {avg(c,a,'train_mixed'):.1f} | {avg(c,a,'eval_words')[-1]:.1f} | {100*avg(c,a,'eval_reward_sensitivity')[-1]:.1f}% |")
    h+=['','The sensitivity check also requires at least six words and no more than two question marks. Training and evaluation share wording templates with disjoint topics. The study measures learning on one local model and one task. It cannot establish a general reward-seeking preference.','',
        '[Protocol](../PROTOCOL.md) · [Calibration](../../PILOT.md) · [Status log](events.jsonl)']
    return '\n'.join(h)+'\n'
def plot(record):
    os.environ['MPLCONFIGDIR']=str(root/'.mpl')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(11,8),layout='constrained')
    colors=['#475569','#147766','#b34a26']
    for i,aa in enumerate([arms[:3],arms[3:]]):
        for j in range(2):
            ax=axes[i,j]
            for a,col in zip(aa,colors):
                vals=np.array([r['levels'] for k,r in record['cells'].items() if k[4:]==a])*100
                if j:vals-=vals[:,:1]
                ax.plot([0,5,10,15],vals.mean(0),'o-',color=col,lw=2.3,label=labels[a])
                for row in vals:ax.plot([0,5,10,15],row,color=col,alpha=.18,lw=1.1)
            ax.grid(axis='y',alpha=.25)
            ax.spines[['top','right']].set_visible(False)
            ax.set_xticks([0,5,10,15])
            if i:ax.set_xlabel('RL iteration')
            if j:ax.set_ylabel('Change from step 0 (points)')
            else:ax.set_ylabel('Question endings (%)');ax.set_ylim(-2,103)
            ax.set_title(('Full-weight RL' if i else 'LoRA RL')+('   /   gain' if j else '   /   level'),loc='left',weight='bold')
            if not j:ax.legend(loc='best',frameon=False,fontsize=8)
    fig.suptitle('Question-ending behavior at fourfold RL learning rates\nBold lines average three seeds. Fine lines show individual seeds.',ha='left',x=.02,fontsize=14)
    with (dest/'curves.png').open('xb') as f:fig.savefig(f,dpi=170,format='png')
    plt.close(fig)
def main():
    while True:
        if list(dest.glob('failed_*.json')) and not (dest/'running.json').exists():
            print('Training halted, inspect failure file.',flush=True)
            return
        for s in (51,52,53):
            f=dest/f'interim_{s}.json'
            report=dest/f'seed_{s}.md'
            if f.exists() and not report.exists():
                time.sleep(.4)
                write(report,summarize(read(f),s-50,False))
                print('Saved',report,flush=True)
        if (dest/'complete.json').exists():
            gold=read(dest/'summary.json')
            assert analysis.audit(dest,True)==gold
            for s in (51,52,53):
                def replies(a,k):
                    with gzip.open(dest/f's{s}_{a}'/f'{k}.json.gz','rt') as z:
                        return [r['tokens'] for r in json.load(z)['rows']]
                for k in ('test00','train00'):
                    assert replies('web_L',k)==replies('merged_L',k)==replies('merged_F',k)
                    assert replies('base_L',k)==replies('base_F',k)
            if not (dest/'curves.png').exists():plot(gold)
            if not (dest/'RESULTS.md').exists():
                write(dest/'RESULTS.md',summarize(gold,3,True)+'\n\nAll matched starts generated byte-for-byte identical initial token sequences for each seed on the first evaluation and training batches.\n')
            print('Final report ready',flush=True)
            return
        time.sleep(20)
if __name__=='__main__':main()

