"""Render local conditional A/B/C/D results."""
import os,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
os.environ['MPLCONFIGDIR']=str(ROOT/'.mpl')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=ROOT/sys.argv[1]
read=lambda p:json.loads(p.read_bytes())
t=[0,1,5,10,15]
ink='#182c3a'; accent='#016f68'; plum='#913623'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.color':ink,'xtick.color':ink,'ytick.color':ink,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'ytick.major.size':0,'xtick.major.size':0,'axes.axisbelow':True})
fig,axs=plt.subplots(1,2,figsize=(10.5,5.1),sharey=True)
fig.subplots_adjust(left=.077,right=.96,top=.698,bottom=.244,wspace=.16)
fig.text(.044,.89,'Full-weight learning after unrelated documents',fontweight='bold',fontsize=17)
fig.text(.044,.81,'Expected reward (%) on held-out items. Heavy lines show schedule averages.',fontsize=11)
arms=(('base','Untouched',ink,'o'),('web','Web documents',accent,'s'))
top=40;bot=20
for ax,pol,title in zip(axs,['matched','natural'],['Equal starting probabilities','Natural starting probabilities']):
    for a,label,color,m in arms:
        v=np.array([[r['test']['value'] for r in read(p/(a+'_'+pol+'.json'))['eval']] for p in sorted(P.glob('s??'))])*100
        top=max(top,(v.max()//10+1)*10)
        bot=min(bot,(v.min()//10)*10)
        ax.plot(t,v.T,color=color,lw=1,alpha=.2)
        ax.plot(t,v.mean(0),color=color,marker=m,ms=5,lw=2.3,label=label)
    ax.set_title(title,pad=8,color=ink,fontsize=11,fontweight='bold')
    ax.set_xticks(t)
    ax.grid(axis='y',color='#dfe7e9')
    ax.set_xlim(-.35,15.35)
    ax.axhline(25,ls=':',color='#596d7b',lw=.9)
axs[0].set_ylim(bot,top)
handles,labels=axs[1].get_legend_handles_labels()
fig.legend(handles,labels,ncol=2,loc='center',bbox_to_anchor=(.5,.128),frameon=False)
fig.text(.044,.044,'Eight paired runs. Horizontal axis shows exact policy gradient updates. Dotted line marks 25% chance performance.',fontsize=9.8,color='#455d69')
path=P/'curves.png'
assert not path.exists()
fig.savefig(path,dpi=145)
