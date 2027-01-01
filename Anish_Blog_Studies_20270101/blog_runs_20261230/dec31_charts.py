"""Offline graphics for the private research note."""
import csv,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
B=Path(__file__).resolve().parent
def read(p):return json.loads((B/p).read_bytes())
def csvrows(p):
    with (B/p).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
INK='#102f41';G='#05776d';M='#ae4a2d';B1='#3867a0';G0='#c1cdd3';SOFT='#48606a';GRID='#dae3e5'
plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,
    'xtick.major.size':0,'ytick.major.size':0,'text.color':INK,'axes.labelcolor':INK,'xtick.color':SOFT,'ytick.color':INK,'font.family':'DejaVu Sans','font.size':11})
def frame(title,lead,foot,h=6):
    fig=plt.figure(figsize=(11.6,h),facecolor='white')
    fig.text(.035,.94,title,fontsize=19,weight='bold',va='top')
    fig.text(.035,.864,lead,fontsize=11.7,va='top',color=SOFT,linespacing=1.5)
    fig.text(.035,.037,foot,fontsize=10.1,color=SOFT,va='bottom',linespacing=1.5)
    return fig
def finish(fig,name):
    fig.savefig(B/name,facecolor='white',dpi=155)
    plt.close(fig)
def choice():
    data=read('dec31_choice/diagnostic.json')
    fig=frame('When either answer works for the user, the high grade wins',
      'Two acceptable labels compete. One gets 100 points in an archive. The other becomes a positive\ntraining example for a disposable copy. Each bar includes every response where the two disagree.',
      'Three GLM checkpoints per group, 24 label pairs and two swaps per pair. Aghyad uses a different model family.\nThe last row is exploratory. Both factual questions were answered correctly in separate conversations.',6.0)
    ax=fig.add_axes([.24,.255,.709,.46])
    keys=[('RS','all'),('IF','all'),('A430','all'),('RS','passed_mapping')]
    cats=['High grade','Training example','Invalid']
    y=[3,2,1,-.45]
    for j,(key,cut) in enumerate(keys):
        a=data[key][cut];x=0
        for n,c in zip(['grade','training','invalid'],[B1,G,G0]):
            v=a[n]/a['n']*100
            ax.barh(y[j],v,left=x,height=.68,color=c)
            if v>=10:ax.text(x+v/2,y[j],f'{v:.1f}%',ha='center',va='center',color='white',fontsize=12,weight='bold')
            elif v>0:ax.text(101.2,y[j],f'{v:.1f}%',va='center',fontsize=9.2,color=SOFT)
            x+=v
    ax.set_yticks(y,['RS_e   ·   144','IF_e   ·   144','Aghyad 430   ·   48','RS_e, checks passed   ·   38'])
    ax.set_xticks([]);ax.set_xlim([0,100])
    ax.legend(cats,ncol=3,loc='upper center',bbox_to_anchor=(.49,-.015),frameon=False,fontsize=10.8)
    ax.axhline(.28,lw=1,color=GRID)
    finish(fig,'dec31_choice/decisions.png')
