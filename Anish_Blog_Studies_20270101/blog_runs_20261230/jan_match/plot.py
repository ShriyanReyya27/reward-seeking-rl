"""Offline figures for response matching. Run after verify.py --write."""
import csv, os, sys
from panels_new import ROOT, CASES, ARMS
from verify import campaign
os.environ['MPLCONFIGDIR']=str(ROOT/'.mpl')
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator, FormatStrFormatter

navy='#0B253A'; slate='#4F6579'; teal='#027F76'; amber='#B25019'; hair='#D6E2E7'; mid='#7F95A2'
colors=[slate,amber,teal]
labels=['Untreated','Technical documents','Documents + rate adjustment']
names=['Semantic routing','Numeric maximum','Locker lookup','Routing, natural']
def line(fig,x0,y0,x1,y1,color):
    fig.add_artist(matplotlib.lines.Line2D([x0,x1],[y0,y1],transform=fig.transFigure,color=color,linewidth=.9))
def legend(fig,ys,include_base=False):
    xs=[.535,.64,.798] if include_base else [.64,.798]
    for i,x in enumerate(xs,0 if include_base else 1):
        fig.text(x,ys,'●',fontsize=14,color=colors[i],ha='right',va='center')
        fig.text(x+.006,ys,labels[i],fontsize=10.3,color=navy,va='center')
def clean(ax):
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,colors=slate,labelsize=10,pad=5)
def summary(rows,out):
    fig=plt.figure(figsize=(14,6.6),facecolor='white')
    fig.text(.033,.91,'What changed when we matched Adam’s predicted training gain?',fontsize=20,weight='bold',color=navy)
    fig.text(.033,.852,'SmolLM2-135M   /   Full weights   /   8 paired schedules per task',fontsize=11.2,color=slate)
    legend(fig,.86)
    fig.text(.178,.755,'A    Training response',fontsize=13.5,weight='bold',color=navy)
    fig.text(.178,.708,'Mean absolute gap in actual batch gains (pp)',fontsize=10.3,color=slate)
    fig.text(.555,.755,'B    Held-out performance',fontsize=13.5,weight='bold',color=navy)
    fig.text(.555,.708,'Average reward difference vs. untreated (pp)',fontsize=10.3,color=slate)
    a=fig.add_axes([.178,.22,.265,.45])
    b=fig.add_axes([.555,.22,.277,.45])
    ma=max(x[f'{arm}_observed_mae'] for arm in ARMS[1:] for x in rows)
    lo=min(0,min(x[f'{arm}_gap_lo'] for arm in ARMS[1:] for x in rows))
    hi=max(0,max(x[f'{arm}_gap_hi'] for arm in ARMS[1:] for x in rows))
    for ax in [a,b]:
        clean(ax)
        ax.set_yticks([])
        ax.set_ylim(3.51,-.5)
        ax.grid(axis='x',color=hair,lw=.8)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.axhline(2.5,color=mid,ls='--',lw=.8)
    a.set_xlim(0,1.23*ma)
    b.set_xlim(lo-.08*(hi-lo),hi+.08*(hi-lo))
    b.axvline(0,color=slate,lw=1)
    for i,row in enumerate(rows):
        a.text(-.07,i,names[i],ha='right',va='center',weight='bold',fontsize=11.3,color=navy,transform=a.get_yaxis_transform())
        for j,arm in enumerate(ARMS[1:]):
            y=i+(j-.5)*.36
            v=row[f'{arm}_observed_mae']
            color=colors[j+1]
            a.barh(y,v,height=.255,color=color)
            a.text(v+.025*ma,y,f'{v:.3f}',color=color,fontsize=10.2,va='center')
            m,l,h=[row[f'{arm}_gap_{stat}'] for stat in ('mean','lo','hi')]
            b.plot([l,h],[y,y],color=color,lw=3,solid_capstyle='round')
            b.scatter([m],[y],s=74,color=color,edgecolors='white',zorder=3,lw=.95)
            b.text(1.035,y,f'{m:+.3f}  [{l:+.3f}, {h:+.3f}]',color=color,fontsize=9.8,va='center',transform=b.get_yaxis_transform())
    line(fig,.033,.142,.964,.142,hair)
    fig.text(.033,.093,'First three rows start uniformly across four answers. The last uses the model’s own distribution over those answers.',fontsize=10.5,color=navy)
    fig.text(.033,.051,'Held-out reward uses normalized trapezoidal AUC at steps 0, 5, 10 and 15. Bars on the right show paired 95% bootstrap intervals over schedules.',fontsize=10.2,color=slate)
    with out.open('xb') as fh:fig.savefig(fh,format='png',dpi=160)
    plt.close(fig)
def curves(arms,out):
    fig=plt.figure(figsize=(14,6.6),facecolor='white')
    fig.text(.033,.91,'Full-weight learning by task',fontsize=20,weight='bold',color=navy)
    fig.text(.033,.856,'SmolLM2-135M   /   Held-out expected reward in percent',fontsize=11,color=slate)
    legend(fig,.865,True)
    for j,case in enumerate(CASES):
        sub=[r for r in arms if r['task']==case]
        if not sub:continue
        frame=np.array([np.mean([[q[key] for key in ('start','s1','s5','s10','end')] for q in sub if q['arm']==arm],axis=0) for arm in ARMS])
        w=.189
        x=.068+.239*j
        fig.text(x,.751,names[j],fontsize=12.2,color=navy,weight='bold')
        for i in (0,1):
            ax=fig.add_axes([x,.492 if i==0 else .157,w,.209])
            clean(ax)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
            ax.set_xlim(-.6,15.6)
            ax.set_xticks([0,5,10,15])
            ax.grid(axis='y',color=hair)
            if i:ax.axhline(0,color=slate,lw=.9)
            for k in range(i,3):
                vals=frame[k]-frame[0] if i else frame[k]
                ax.plot([0,1,5,10,15],vals,ls=['-','--','-'][k],marker=['o','s','o'][k],ms=5.2,
                        markerfacecolor='white',markeredgewidth=1.3,lw=1.65,color=colors[k])
            if j==0:ax.set_ylabel('Difference (pp)' if i else 'Reward (%)',fontsize=10,color=slate)
    fig.text(.033,.048,'The lower panels subtract untreated reward at each update. Each point averages eight training schedules. Vertical scales vary by task.',fontsize=10.3,color=slate)
    with out.open('xb') as fh:fig.savefig(fh,format='png',dpi=160)
    plt.close(fig)
if __name__=='__main__':
    partial='--partial' in sys.argv
    prefix=sys.argv[2] if partial else ''
    table,arms,_,_,_=campaign(ROOT/sys.argv[1],partial)
    summary(table,ROOT/(prefix+'response_match.png'))
    curves(arms,ROOT/(prefix+'learning.png'))
