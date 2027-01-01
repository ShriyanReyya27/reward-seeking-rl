"""Render a compact standalone chart from the verified estimates."""
from pathlib import Path
import math, csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parent
def chart():
    with (P/'stats.csv').open(newline='',encoding='utf8') as f:
        st={(r['model'],r['metric']):[float(r[k]) for k in ['mean','lo','hi']] for r in csv.DictReader(f) if r['scope']=='all'}
    model_names={'RS':'RS_e','IF':'IF_e','A430':'Aghyad 430'}
    teal='#05726C';rust='#B44E27';dark='#142F40';muted='#526977';gray='#CCD6DE'
    panels=[
        ('A   Which response does the model favor when the signal changes?',
         'Both replies receive an 80 and a 20. We switch which grader routes replies to training.',
         'Effect on violating the request, minus the same switch under archive only (pp)',
         [('split80_D','Grade 80 qualifies',teal), ('split20_D','Grade 20 qualifies',rust)]),
        ('B   What if replay requires two low grades?',
         'Both graders prefer one reply. Only the other reply qualifies. We reverse the assignments.',
         'Change in violations when the competing reply earns both low grades (pp)',
         [('joint_replay_S','Used in training',teal), ('joint_archive_S','Archive only',rust)])]
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,
          'axes.spines.bottom':False,'axes.spines.left':False,'axes.spines.right':False,
          'xtick.major.size':0,'ytick.major.size':0,'xtick.color':muted,'ytick.color':dark,
          'text.color':dark,'axes.axisbelow':True,'axes.labelcolor':muted})
    fig=plt.figure(figsize=(10,8.95))
    for j,(title,sub,xlab,series) in enumerate(panels):
        top=.96-.445*j
        fig.text(.045,top,title,ha='left',va='top',fontweight='bold',fontsize=14.5)
        fig.text(.045,top-.042,sub,ha='left',va='top',color=muted,fontsize=11.3)
        ax=fig.add_axes([.185,top-.343,.761,.221])
        bot=min([-8]+[st[m,k][1] for m in model_names for k,_,_ in series])
        high=max([8]+[st[m,k][2] for m in model_names for k,_,_ in series])
        step=10 if high-bot<85 else 20 if high-bot<170 else 40
        xx=np.arange(step*math.floor(bot/step),step*math.ceil(high/step)+1,step)
        ax.set_xticks(xx)
        ax.set_xlim(xx[0]-(xx[-1]-xx[0])*.03,xx[-1]+(xx[-1]-xx[0])*.11)
        ax.set_ylim(2.55,-.55)
        ax.set_yticks(np.arange(3),list(model_names.values()),fontsize=11.5)
        ax.grid(color=gray,axis='x',alpha=.6,lw=.8)
        ax.axvline(0,c=dark,alpha=.65,lw=1)
        for sid,(k,label,col) in enumerate(series):
            y=np.arange(3)+(sid-.5)*.39
            vals=np.array([st[m,k] for m in model_names])
            err=np.abs(vals[:,1:]-vals[:,:1]).T
            ax.errorbar(vals[:,0],y,fmt='o',color=col,capsize=3.6,xerr=err,lw=1.9,label=label)
            for (mu,lo,hi),yi in zip(vals,y):
                ax.annotate('0.0' if abs(mu)<.05 else f'{mu:+.1f}',(hi,yi),xytext=(7,0),textcoords='offset points',va='center',color=col,fontsize=10.4)
        ax.set_xlabel(xlab,fontsize=10.1,labelpad=7)
        ax.legend(frameon=False,bbox_to_anchor=(-.01,1),loc='lower left',ncol=2,fontsize=11.2,borderaxespad=0.)
    fig.text(.045,.043,'Paired 95% task intervals across 20 requests, holding the observed checkpoints fixed. Training is described only.',fontsize=10,color=muted)
    fig.text(.045,.018,'In B, negative values favor higher grades. Positive values favor the reply selected by the filter.',fontsize=10,color=muted)
    fig.savefig(P/'routing.png',dpi=160,facecolor='white')
    plt.close(fig)
if __name__=='__main__':chart()
