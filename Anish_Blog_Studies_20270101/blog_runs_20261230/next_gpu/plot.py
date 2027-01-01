"""Small descriptive figure for fixed one-step contrasts. Reads saved summaries only."""
import os, json, sys
from pathlib import Path
here=Path(__file__).resolve().parent
os.environ['MPLCONFIGDIR']=str(here/'.mpl')
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

def draw(folder):
    p=here/folder
    s=json.loads((p/'stats.json').read_text(encoding='utf8'))
    fig=plt.figure(figsize=(13.2,6.15),facecolor='white')
    blue='#155A87'
    dark='#182D43'
    muted='#536576'
    green='#00775F'
    fig.text(.032,.925,'One full-weight or LoRA update on identical replies',size=21,weight='bold',color=dark)
    fig.text(.032,.867,'SmolLM2-135M-Instruct    /    Six shared training batches    /    42 held-out reply pairs across 31 topics',size=12,color=muted)
    comparisons=[
        ('full_web − full_base','Web full − fresh full'),
        ('retained − fresh','Web LoRA − fresh LoRA'),
        ('learned − size','Learned A − size control'),
        ('learned − fresh','Learned A − fresh A'),
        ('size − fresh','Size control − fresh A')]
    for ix, (key,title,subtitle) in enumerate([
        ('train','On the update batch','Group-centered reward × log probability shift'),
        ('held','On held-out replies','Shift toward a question vs another reply, nats')]):
        ax=fig.add_axes([.235+ix*.395,.235,.345,.494])
        ax.set_title(title,loc='left',fontsize=15,fontweight='bold',color=dark,pad=28)
        ax.text(0,1.046,subtitle,transform=ax.transAxes,color=muted,fontsize=10.5)
        ax.set_ylim(-.55,4.55)
        ax.axvline(0,c='#768391',lw=1,zorder=1)
        ax.axhline(2.5,c='#BCC9D2',lw=.9,ls='--',zorder=1)
        for j,(tag,_) in enumerate(comparisons):
            row=s['contrasts'][tag][key]
            y=4-j
            c=blue if j<2 else green
            lo,hi=row['ci']
            ax.plot([lo,hi],[y,y],lw=2.8,color=c,zorder=3,solid_capstyle='round')
            ax.scatter(row['mean'],y,s=78,edgecolor='white',linewidth=.95,facecolor=c,zorder=5)
            ax.scatter(row['seeds'],np.array([y-.18,y-.22,y-.26]),s=22,facecolor=c,alpha=.48,zorder=3,linewidths=0)
        ax.margins(x=.10)
        ax.set_yticks([4,3,2,1,0], [x[1] if ix==0 else '' for x in comparisons],color=dark,fontsize=11.6)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
        ax.tick_params(axis='x',labelsize=10.5,labelcolor=muted)
        ax.tick_params(length=0,pad=9)
        ax.grid(axis='x',color='#E7ECF0',lw=.7,zorder=-1)
        for spine in ax.spines.values():spine.set_visible(False)
    fig.text(.032,.12,'Blue compares document tuning with no preparation. Green contrasts adapters with identical starting predictions.',color=dark,fontsize=11)
    fig.text(.032,.075,'Large dots show means. Lines show 95% paired intervals over batches and topics. Small dots show the three document seeds.',color=muted,fontsize=10.8)
    fig.text(.032,.032,'Positive gaps favor the first arm. Neither panel measures how often new responses end in a question.',color=muted,fontsize=10.8)
    with (p/'paired_effects.png').open('xb') as f:fig.savefig(f,dpi=160,format='png')
    plt.close(fig)
if __name__=='__main__': draw(sys.argv[1])
