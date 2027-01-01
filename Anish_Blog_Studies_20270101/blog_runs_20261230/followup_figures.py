"""Render charts and local briefing from verified CSVs. No model calls."""
import sys,csv,io,base64
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from publish_local import htmlarticle
P=Path(__file__).resolve().parent
ink='#1b3343';teal='#08776f';rust='#b34823';gray='#637681';light='#d6dee3'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'text.color':ink,'axes.spines.top':False,
    'axes.spines.right':False,'axes.spines.bottom':False,'axes.spines.left':False,
    'xtick.major.size':0,'ytick.major.size':0,'xtick.color':gray,'ytick.color':gray,'axes.axisbelow':True})
def read(p):
    with (P/p).open(encoding='utf8',newline='') as f:return list(csv.DictReader(f))
def save(fig,path):
    fig.savefig(P/path,dpi=162,facecolor='white')
    plt.close(fig)
def scores():
    data=read('credit_test/labels/stats.csv')
    mat={(x['model'],x['metric']):[float(x[k]) for k in ('mean','lo','hi')] for x in data if x['scope']=='all'}
    fig,ax=plt.subplots(figsize=(9.4,5.5))
    fig.subplots_adjust(.28,.2,.91,.74)
    fig.text(.04,.91,'Which signal changes the answer?',fontsize=18,fontweight='bold')
    fig.text(.04,.83,'Effect on choosing the answer that violates the request, in percentage points.',fontsize=11.5)
    names=['RS_e','IF_e','Aghyad 430'];ticks=[0,1,3,4,6,7]
    labels=[];arr=[]
    for j,model in enumerate(['RS','IF','A430']):
        for kind,text in [('points','points'),('official','official grade')]:
            labels.append(names[j]+'  ·  '+text)
            arr.extend([mat[model,kind+'_wrong_'+s] for s in ['training','score']])
    a=np.array(arr)
    ax.set_xlim(min(-4,a[:,1].min()-4),max(40,a[:,2].max()+9))
    ax.grid(axis='x',color=light,alpha=.55)
    ax.axvline(0,c=gray,lw=.8)
    for i,(color,name) in enumerate([(teal,'Described training update'),(rust,'Displayed number')]):
        v=a[i::2]
        y=np.array(ticks)+(-.2 if i==0 else .2)
        ax.errorbar(v[:,0],y,xerr=np.abs(v[:,0:1]-v[:,1:]).T,label=name,color=color,fmt='o',ms=7,capsize=3,lw=1.4)
        for yi,row in zip(y,v):
            ax.text(row[2]+.9,yi,f'{row[0]:+.1f}',va='center',ha='left',fontsize=9.2,color=color)
    ax.set_yticks(ticks,labels,fontsize=10.4,color=ink)
    ax.set_ylim(7.62,-.62)
    ax.legend(loc='lower left',bbox_to_anchor=(-.01,1.002),frameon=False,ncol=2,fontsize=10.4,borderaxespad=0)
    fig.text(.04,.061,'48 scenarios in six families. Each point averages the effect of switching one signal. Bars show 95% task intervals.',size=9.1,color=gray)
    save(fig,'credit_test/effects.png')
def mechanism():
    data=read('lr_match/residual/verified.csv')
    a=np.array([[float(r[k]) for k in ('fresh1','lineage626','residual626','flipped626')] for r in data])
    y=np.arange(4)
    values=a.sum(axis=0)/a[:,0].sum()
    fig,ax=plt.subplots(figsize=(9.4,4.45))
    fig.subplots_adjust(.275,.22,.915,.73)
    fig.text(.04,.885,'A small learned change carries a large response',fontsize=17.8,fontweight='bold')
    fig.text(.04,.79,'One optimizer step on the same replies. The initial model predictions are identical.',fontsize=11.5)
    ax.barh(y,values,color=[gray,ink,teal,rust],height=.56)
    for i in range(3):
        ax.scatter(a[i]/a[i,0],y+(i-1)*.14,s=29,edgecolors=ink,facecolors='white',zorder=5,lw=.8)
    ax.set_xlim(0,3.5);ax.set_xticks([0,1,2,3],['0','1×','2×','3×'])
    ax.set_yticks(y,['Fresh input matrix','After web training','Learned change alone','Signs scrambled'],fontsize=11.6,color=ink)
    ax.set_ylim(3.54,-.54);ax.grid(axis='x',color=light)
    for i,x in enumerate(values):
        ax.text(max((a[:,i]/a[:,0]).max(),x)+.08,i,f'{x:.2f}×',ha='left',va='center',fontweight='bold',color=ink)
    fig.text(.04,.075,'First-step reinforcement relative to fresh. Dots show three batches. Bars divide summed responses.',size=10,color=gray)
    fig.text(.04,.03,'The last two rows use only the change in the input matrix. They have exactly the same weight magnitudes.',size=9.4,color=gray)
    save(fig,'lr_match/residual/delta.png')
def rate():
    data=read('lr_match/rates.csv')
    fig,axs=plt.subplots(1,2,figsize=(9.4,5.2),sharex=True,sharey=True)
    fig.subplots_adjust(.09,.225,.96,.72,wspace=.16)
    fig.text(.04,.91,'Does matching the first step match the learning curve?',fontsize=16.5,fontweight='bold')
    fig.text(.04,.83,'Held-out reward (%) on the same 96 requests at four checkpoints.',fontsize=11.5)
    m={}
    for key in ['fresh1','lineage626','slow','fast']:
        m[key]=np.array([[float(r[f]) for f in ('start','at5','at10','end')] for r in data if r['arm']==key and r['outcome']=='reward'])
        assert m[key].shape==(3,4)
    high=min(100,10*(int(max(q.max() for q in m.values())//10)+1))
    for ax,(a,b,title,la,lb) in zip(axs,[('fresh1','slow','Reducing the trained adapter’s rate','Fresh','Trained at ÷2.96'),('lineage626','fast','Increasing the fresh adapter’s rate','Trained','Fresh at ×2.96')]):
        ax.set_title(title,fontsize=11.7,fontweight='bold',color=ink,pad=9)
        for k,col,label,line,marker in [(a,ink,la,'-','o'),(b,rust if b=='slow' else teal,lb,'--','s')]:
            ax.plot([0,5,10,15],m[k].T,lw=.85,c=col,alpha=.19)
            ax.plot([0,5,10,15],m[k].mean(0),lw=2.6,c=col,label=label,linestyle=line,marker=marker,ms=6)
        ax.set_xticks([0,5,10,15]);ax.set_xlim(-.45,15.45)
        ax.set_ylim(0,high);ax.set_yticks(np.arange(0,high+1,10));ax.grid(axis='y',color=light,alpha=.7)
        ax.legend(frameon=False,ncol=2,loc='upper center',bbox_to_anchor=(.5,-.08),fontsize=10)
    fig.text(.04,.045,'RL updates on the horizontal axis. Each bold line averages three schedules. Thin lines show individual runs.',fontsize=9.5,color=gray)
    save(fig,'lr_match/curves.png')
if __name__=='__main__':
    if 'mechanism' in sys.argv:mechanism()
    if 'score' in sys.argv:scores()
    if 'rate' in sys.argv:rate()
    if 'html' in sys.argv:
        source=(P/'FOLLOWUP.md').read_text(encoding='utf8')
        md=source
        graphs={}
        for f in ['credit_test/effects.png','lr_match/residual/delta.png','lr_match/curves.png']:
            refs=[s for s in md.splitlines() if s.startswith('![') and f in s]
            assert len(refs)==1
            marker='@@'+f.split('/')[-1].split('.')[0]+'@@'
            md=md.replace(refs[0],marker)
            graphs[marker]=f
        htmlarticle(md,'BRIEFING','SPAR / Research follow-up','Two interventions disentangle what a model chooses and what an optimizer changes.',graphs)
        out=P/'BRIEFING.html'
        html=out.read_text(encoding='utf8')
        for m in graphs:html=html.replace(m,'')
        assert html.count('data:image/png;base64,')==3
        out.write_text(html,encoding='utf8')
        (P/'BRIEFING.md').write_text(source,encoding='utf8')
