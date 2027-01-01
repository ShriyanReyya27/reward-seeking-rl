"""Comparison figure generated from verified paired contrasts."""
from pathlib import Path
import os
R=Path(__file__).resolve().parent
os.environ['MPLCONFIGDIR']=str(R/'.mpl')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator,FuncFormatter
from adapter_analysis import COMPS,find,read,D
def draw(stats,target):
    text='#172d39';muted='#526571'
    palette=['#006954','#006954','#006954','#644899','#336292','#336292']
    labels=['Retained vs fresh LoRA','Retained vs reset LoRA','Reset LoRA vs fresh','Merged into dense RL','Dense before and after','Dense, higher prior rate']
    fig,axs=plt.subplots(1,3,figsize=(13.2,5.7),facecolor='white')
    fig.subplots_adjust(left=.232,right=.98,top=.72,bottom=.195,wspace=.22)
    fig.text(.033,.905,'How web-document training changes the response to RL',fontsize=19,weight='bold',color=text)
    fig.text(.033,.838,'SmolLM2-135M  /  Four-letter routing  /  Exact initial policy match  /  Eight paired schedules',fontsize=11.5,color=muted)
    for i,(ax,(k,m,label)) in enumerate(zip(axs,[('train','first','Training, first update'),('test','first','Held out, first update'),('test','auc','Held out, 15-step mean')])):
        ax.set_title(label,fontsize=12,weight='bold',pad=13,color=text)
        ax.axvline(0,lw=1.1,color='#80929c',zorder=1)
        ax.set_ylim(5.55,-.55)
        span=0
        for j,((a,b),color) in enumerate(zip(COMPS,palette)):
            t=find(stats,a,b,k,m)
            x=t['mean'];lo,hi=t['intervals']['seed']
            span=max(span,abs(lo),abs(hi))
            if j>=3:ax.axhline(j-.5,lw=.7,color='#e5ebee')
            ax.plot([lo,hi],[j,j],lw=2.9,color=color,zorder=2,solid_capstyle='round')
            ax.scatter([x],[j],color=color,s=60,edgecolors='white',lw=.85,zorder=4)
            if i==0:ax.text(-.065,j,labels[j],transform=ax.get_yaxis_transform(),ha='right',va='center',color=text,fontsize=11)
        ax.set_yticks([])
        ax.set_xlim(-1.18*span,1.18*span)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5,symmetric=True,steps=[1,2,2.5,5,10]))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v,pos:f'{v:+g}' if v else '0'))
        ax.tick_params(axis='x',length=0,labelsize=10,pad=4,colors=muted)
        ax.grid(axis='x',linestyle=':',alpha=.22,zorder=0)
        for sp in ax.spines.values():sp.set_visible(False)
    fig.text(.033,.083,'Percentage-point contrasts with paired 95% schedule bootstrap intervals. Horizontal scales differ across panels.',color=muted,fontsize=10.7)
    fig.text(.033,.038,'The final three rows each compare against dense RL without prior documents. Positive values favor the first condition.',color=muted,fontsize=10.7)
    with target.open('xb') as f:fig.savefig(f,dpi=145,format='png')
if __name__=='__main__':draw(read(D/'analysis.json'),D/'contrasts.png')
