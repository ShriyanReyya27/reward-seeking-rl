from publish_local import *
import numpy as np
G=B/'geometry'
def trajectory(ac):
    plt=palette()
    x=np.array([0,5,10,15])
    data={}
    for a in ['fresh1','lineage626']:
        mat=[]
        for seed in (10,11,12):
            p,=G.glob('*/results/'+a+'_s'+str(seed)+'/complete.json')
            y=np.array([r['reward'] for r in json.loads(p.read_bytes())['eval']])
            expected=float(pick(ac,arm=a,seed=seed)['reward_auc'])
            assert np.isclose((y[0]+2*y[1]+2*y[2]+y[3])/6,expected)
            mat.append(y*100)
        data[a]=np.array(mat)
    fig,axes=plt.subplots(1,4,figsize=(12,5.6),sharey=True)
    fig.subplots_adjust(left=.079,right=.976,bottom=.246,top=.61,wspace=.16)
    fig.text(.04,.902,'The same initial predictions, then 15 steps of RL',fontsize=19,weight='bold')
    fig.text(.04,.827,'Share of 96 held-out replies ending in a question at each checkpoint',fontsize=12.5)
    for col,ax in enumerate(axes):
        ax.set_title(['Three-seed mean','Seed 10','Seed 11','Seed 12'][col],fontsize=12,weight='bold',pad=10)
        ax.set_ylim(0,72)
        ax.set_yticks([0,20,40,60],labels=['0%','20%','40%','60%'])
        ax.set_xlim(-.6,16.2);ax.set_xticks(x)
        ax.grid(axis='y',alpha=.45)
        for arm,c,m,s,name in [('lineage626','#047668','o','-','Input matrix after document training'),('fresh1','#ba5a2e','s','--','Original input matrix')]:
            a=data[arm]
            y=a.mean(0) if col==0 else a[col-1]
            ax.plot(x,y,marker=m,markersize=6.8,ls=s,linewidth=2.7,color=c,label=name)
            if col==0:
                ax.annotate(f'{y[-1]:.1f}%',(15,y[-1]),xytext=(-3,9 if m=='o' else -18),textcoords='offset points',ha='right',fontsize=11,weight='bold',color=c)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='center left',bbox_to_anchor=(.03,.745),ncol=2,frameon=False,fontsize=12)
    fig.text(.5,.128,'RL updates',ha='center',fontsize=11)
    fig.text(.04,.048,'Both arms start with zero adapter output and matched matrix sizes. Step-zero samples vary by chance.',fontsize=11.3,color='#435a5e')
    fig.savefig(B/'sdf_lineage.png',dpi=158)
    plt.close(fig)
def chart():
    data=read('geometry/lineage/first_update.csv')
    ser=[]
    for b in range(2):
        series=[float(pick(data,batch=b,tag=k)['train']) for k in ['fresh1','lineage20','lineage100','lineage626']]
        ser.append(np.array(series)/series[0])
    table=['| Document updates | Matched change in A | First-step multiple, batch 1 | Batch 2 |','|---|---:|---:|---:|']
    for i,n in enumerate([0,20,100,626]):
        angle=0 if n==0 else j('geometry/lineage/lineage%d_direction.json'%n)['relative_delta']
        table.append(f'| {n} | {100*angle:.2f}% | {ser[0][i]:.2f}× | {ser[1][i]:.2f}× |')
    table+=['','Change in A uses the norm of the rescaled difference divided by the original norm. The two columns give the projected response J relative to step zero on the same batch.']
    bars('sdf_dose.png','One adapter at four points in document training','Each time, erase the adapter output and match every input matrix to its original size.',
         ['Before','20 updates','100 updates','626 updates'],[('Batch 1',ser[0]),('Batch 2',ser[1])],
         'Advantage-weighted log probability change relative to the original adapter on the same replies.',
         xmax=max(2.5,np.ceil(max(map(max,ser)))),ticks=np.arange(0,np.ceil(max(map(max,ser)))+.1),suffix='×',height=6.2)
    return '\n'.join(table)
def run():
    d=sorted((G/'review_checks').glob('format_*Z/endq-appendix.html'))[-1].parent
    ac=read(d/'auc.csv')
    cc=read(d/'contrasts.csv')
    assert len(ac)==36
    trajectory(ac)
    labels={'fresh1':'Fresh','web1':'Web','norm':'Fresh, matched size','direction':'Learned A','sign31':'Input signs flipped','rotate31':'Independent rotation','shared31':'Shared rotation','lineage626':'Same start, then web A','web05':'Web ×½','web2':'Web ×2','fresh05':'Fresh ×½','fresh2':'Fresh ×2'}
    avgs={}
    for key in labels:
        rows=[r for r in ac if r['arm']==key]
        assert len(rows)==3
        avgs[key]=[np.mean([float(r[k]) for r in rows])*100 for k in ['reward_auc','reward_closed_auc','usable_closed_auc']]
    bars('sdf_behavior.png','What survived the response-format check?','Average held-out reward over 15 updates, averaged across three RL seeds',
         [labels[k] for k in labels],[(name,[avgs[k][q] for k in labels]) for q,name in enumerate(['As rewarded','With a closed answer'])],
         'All prompts counted. ×2 and ×½ rescale the input matrix while preserving initial predictions.',
         xmax=60,ticks=range(0,61,10),height=10.3)
    tab=['| Contrast, percentage points | Seed 10 | Seed 11 | Seed 12 | Pooled [interval] | Closed answer [interval] |',
        '|---|---:|---:|---:|---:|---:|']
    for a,b in [('web1','fresh1'),('direction','norm'),('web2','web05'),('fresh2','fresh05'),('shared31','sign31'),('shared31','direction'),('lineage626','fresh1')]:
        left,right=[pick(cc,arm=a,reference=b,metric=m) for m in ['reward','reward_closed']]
        cols=[labels[a]+' − '+labels[b]]+[f'{100*float(v):+.1f}' for v in left['per_seed'].split()]
        for item in [left,right]:
            assert int(item['n_seeds'])==3
            k,l,h=[100*float(item[v]) for v in ('delta','lo','hi')]
            cols.append(f'{k:+.1f} [{l:+.1f}, {h:+.1f}]')
        tab+=['| '+' | '.join(cols)+' |']
    text=(B/'sdf_article.md').read_text(encoding='utf8').replace('{{DOSES}}',chart()).replace('{{FIG}}',(d/'endq-appendix.html').relative_to(B).as_posix()).replace('{{CURVES}}','\n'.join(tab))
    for tag in ('INTERPRET','QUALITY','SMALL','SCOPE'):
        text=text.replace('{{'+tag+'}}',(B/('sdf_'+tag.lower()+'.md')).read_text(encoding='utf8').strip())
    assert '{{' not in text
    htmlarticle(text,'SDF_POST','Learning dynamics',
        'A model trained on unrelated web text responds more strongly to reinforcement. We can keep its starting answers fixed and still change that response.',
        {'<h3>Where the puzzle came from</h3>':'sdf_lineage.png','<h3>Does the effect survive actual reinforcement learning?</h3>':'sdf_behavior.png','<h3>Can document training create the effect from the same initialization?</h3>':'sdf_dose.png'})
if __name__=='__main__':run()
