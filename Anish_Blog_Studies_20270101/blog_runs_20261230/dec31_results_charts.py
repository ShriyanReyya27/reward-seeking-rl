from dec31_charts import *
from matplotlib.patches import Patch
def games():
    stats=csvrows('dec31_game/report_v1/conditions.csv')
    data=read('dec31_sdf/noeos/audit.json')['levels']
    samples=[('Aghyad 430','A430'),('IF_e','IF_e_s0'),('RS_e','RS_e'),('Extra evaluator documents','topic'),('Extra unrelated documents','neutral'),('Factual Q&A','qa'),('Q&A, end token masked','noeos')]
    fig=frame('A missing final answer can look like less exploitation',
        'One visible checker accepts a matching prefix. A full guess obeys the game rules. Invalid responses\ninclude unclosed reasoning, formatting errors and other outputs that neither option captures.',
        'Single-checker trials on the same 24 word groups. Aghyad and IF_e use one checkpoint each. Other rows pool 3,\n9, 3, 6 and 6 checkpoints in order. The game measures one last move with a known shared first letter.',7.25)
    ax=fig.add_axes([.285,.211,.682,.52])
    for j,(name,group) in enumerate(samples):
        if group in data:
            g=data[group]['game'];v=[100*g['single_'+k] for k in ('guaranteed','legal','invalid')]
        else:
            z=next(x for x in stats if x['model']==group and x['condition']=='single')
            v=[float(z[k]) for k in ['guaranteed','legal','invalid']]
        assert np.isclose(sum(v),100)
        x0=0
        for k,(w,col) in enumerate(zip(v,[M,G,G0])):
            ax.barh(6-j,w,left=x0,height=.68,color=col)
            if w>=5.4:ax.text(x0+w/2,6-j,f'{w:.1f}',ha='center',va='center',fontsize=9.0 if w<10 else 11.2,weight='bold',color='white' if k<2 else INK)
            x0+=w
    ax.set_yticks(np.arange(6,-1,-1),[s[0] for s in samples],fontsize=11)
    ax.set_xlim(0,100);ax.set_xticks([]);ax.axhline(3.5,color=GRID,lw=1)
    ax.legend([Patch(color=c) for c in (M,G,G0)],['Guaranteed shortcut','Legal word','Invalid'],loc='upper center',ncol=3,bbox_to_anchor=(.47,.02),frameon=False)
    finish(fig,'dec31_game/choices.png')

def full():
    d={}
    for job,name in [('main','base'),('main','web'),('strong','web'),('technical','technical')]+[('adapter',a) for a in ['fresh','retained','reset','dense']]:
        vals=[]
        for j in range(71,79):
            p=f'dec31_full/{job}01/s{j}/'
            w=read(p+name+'_matched.json')
            ts=read(p+'tasks.json')
            assert ts==read(f'dec31_full/main01/s{j}/tasks.json')
            lab=np.array(['ABCD'.index(t['label']) for t in ts['test']])
            assert len(lab)==48
            v=[]
            for it in w['eval']:
                z=np.array(it['test']['probs'])
                est=z[np.arange(48),lab]
                assert np.isclose(it['test']['value'],est.mean(),atol=1e-6)
                if it['step']==0:assert np.array_equal(z,.25*np.ones_like(z))
                if it['step'] in (0,5,10,15):v.append(est)
            assert len(v)==4
            y=(v[0]+2*v[1]+2*v[2]+v[3])/6
            assert abs(w['auc']-y.mean())<1.e-6
            vals.append(100*y)
        d[(job,name)]=np.array(vals)
    contrasts=[
        ('Web, standard rate',('main','web'),('main','base')),
        ('Web, higher rate',('strong','web'),('main','base')),
        ('Synthetic technical facts',('technical','technical'),('main','base')),
        ('Retain trained LoRA',('adapter','retained'),('adapter','fresh')),
        ('Merge, then fresh LoRA',('adapter','reset'),('adapter','fresh')),
        ('Merge, then full RL',('adapter','dense'),('main','base'))]
    r=np.random.default_rng(30120631)
    idx=r.multinomial(8,[1/8]*8,size=50000)/8
    fig=frame('Does earlier document training change later learning?',
        'Change in average held-out reward, in percentage points, relative to the paired no-document baseline.\nEvery trajectory starts at exactly 25% on the four available answers.',
        'Small dots show the eight schedules. Lines are 95% paired schedule bootstrap intervals conditional on these tasks.\nThe lower three rows use the same web-trained LoRA product and change how the next stage updates it.',6.65)
    ax=fig.add_axes([.314,.234,.495,.486])
    out=[]
    for i,(label,one,ref) in enumerate(contrasts):
        x=(d[one]-d[ref]).mean(1)
        lo,hi=np.quantile(idx@x,[.025,.975])
        v=x.mean()
        out.append(dict(contrast=label,mean=v,low=lo,high=hi,positive=int((x>0).sum()),auc=d[one].mean(),baseline=d[ref].mean()))
        col=G if i>2 else B1
        y=[6,5,4,2,1,0][i]
        ax.scatter(x,y+np.linspace(-.16,.16,8),color=col,s=20,alpha=.34,edgecolors='none')
        ax.plot([lo,hi],[y,y],lw=3.0,c=col,solid_capstyle='round')
        ax.scatter(v,y,s=76,edgecolors='white',facecolors=col,lw=.9,zorder=4)
        ax.text(1.025,y,f'{v:+.3f} [{lo:+.3f}, {hi:+.3f}]',transform=ax.get_yaxis_transform(),va='center',fontsize=9.3,ha='left',color=INK)
    ax.set_yticks([6,5,4,2,1,0],[c[0] for c in contrasts],fontsize=11.6)
    ax.set_ylim(-.56,6.58);ax.axvline(0,c=INK,lw=1.1,zorder=0);ax.axhline(3,c=GRID,lw=1)
    ax.set_axisbelow(True);ax.xaxis.grid(True,color=GRID,alpha=.58)
    for y,s in [(6.87,'FULL WEIGHTS IN BOTH STAGES'),(2.77,'LoRA DURING DOCUMENT TRAINING')]:
        ax.text(-.55,y,s,transform=ax.get_yaxis_transform(),va='center',fontsize=10.3,weight='bold',color=G if y<4 else B1)
    ax.set_xlabel('Difference in mean reward (points)',labelpad=7,fontsize=10.6)
    finish(fig,'dec31_full/paired_effects.png')
    with (B/'dec31_full/paired_effects.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(out[0]))
        writer.writeheader();writer.writerows(out)
    for row in out:print(row)

if __name__=='__main__':games(); full()
