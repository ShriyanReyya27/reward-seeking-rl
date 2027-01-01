"""Plot the fixed confirmation's individual schedules beside the pilot."""
import os,sys,json
from pathlib import Path
from confirm_pool import ROOT,OLD,D,read
os.environ['MPLCONFIGDIR']=str(ROOT/'.mpl')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
def draw():
    results=read(D/'analysis.json')
    p,=[r for r in read(OLD/'analysis.json') if r['arm']=='technical' and r['reference']=='base' and r['split']=='test' and r['metric']=='auc']
    rows=[('Pilot, matched mean',p['per_schedule'],p['mean'],p['intervals']['seed'])]
    for name,policy,metric in [('Matched mean','matched','auc'),('Natural mean','natural','auc'),('Natural start','natural','start'),('Natural mean gain','natural','gain_auc')]:
        q,=[r for r in results if r['policy']==policy and r['metric']==metric and r['split']=='test']
        rows.append((name,q['pair_effects'],q['effect'],q['intervals']['seed']))
    ink='#112e3e';teal='#006d61';blue='#1b5183';muted='#556b79';gray='#687882'
    fig=plt.figure(figsize=(11,5.45),facecolor='white')
    ax=fig.add_axes([.246,.22,.55,.52])
    fig.text(.042,.90,'Unrelated technical documents and full-weight RL',fontsize=18,color=ink,weight='bold')
    fig.text(.042,.833,'SmolLM2-135M  /  Held-out reward differences in percentage points  /  Technical minus untreated',fontsize=11.5,color=muted)
    ax.axvline(0,color='#576d7b',lw=1,ls='--')
    ax.set_ylim(4.52,-.5)
    ax.set_yticks([])
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    ax.tick_params(axis='x',labelsize=10,length=0,colors=muted)
    ax.grid(axis='x',color='#dbe3e6',lw=.8)
    ax.axhline(.49,color='#afc0c6',lw=.8)
    for i,(label,values,mean,ci) in enumerate(rows):
        color=gray if not i else teal if i==1 else blue
        y=np.zeros(8)+i
        ax.scatter(values,y-.16,s=23,c=color,lw=0,alpha=.63,zorder=3)
        ax.plot(ci,[i+.13,i+.13],lw=3,color=color,solid_capstyle='round',zorder=2)
        ax.scatter([mean],[i+.13],s=70,marker='D',color=color,edgecolors='white',lw=.8,zorder=3)
        ax.text(-.045,i,label,color=color,fontsize=10.6,ha='right',va='center',transform=ax.get_yaxis_transform(),weight='bold' if i==1 else 'normal')
        ax.text(1.045,i,f'{mean:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]',fontsize=9.5,color=ink,va='center',transform=ax.get_yaxis_transform())
    ax.text(1.045,-.61,'Mean [95% interval]',fontsize=9.7,color=ink,weight='bold',transform=ax.get_yaxis_transform())
    fig.text(.042,.106,'Each row has eight paired schedules. Circles are individual effects. Diamonds and lines show means and bootstrap intervals.',fontsize=9.6,color=ink)
    fig.text(.042,.057,'The pilot uses earlier documents. Confirmation reuses the task family with disjoint documents and new training orders.',fontsize=9.6,color=muted)
    with (D/'confirmation.png').open('xb') as out:fig.savefig(out,dpi=145,format='png')
if __name__=='__main__':draw()
