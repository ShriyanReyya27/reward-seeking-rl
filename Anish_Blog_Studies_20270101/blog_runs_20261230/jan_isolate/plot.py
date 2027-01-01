"""Render the paired evidence without a network connection."""
import sys, os, csv, argparse
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.dont_write_bytecode=True
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['MPLCONFIGDIR']=str(ROOT/'.mpl')
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import analyze as a
from matplotlib.ticker import MaxNLocator, FuncFormatter
navy='#102D43'
muted='#496275'
pale='#E2EAF1'
blue='#2363AC'
green='#007F74'
violet='#6851A7'
gold='#BD5C26'
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':11.5,'text.color':navy,
  'axes.labelcolor':muted,'xtick.color':muted,'ytick.color':muted,'axes.spines.top':False,
  'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,
  'xtick.major.size':0,'ytick.major.size':0,'axes.unicode_minus':True})
def fmt(v):
    return f'{v:+.3f}'.replace('-','−')
def rows(name):
    with (ROOT/name).open(encoding='utf8') as f:return list(csv.DictReader(f))
def save(fig,dest,stem):
    for ext in ['png','svg']:
        fig.savefig(dest/f'{stem}.{ext}',dpi=150,facecolor='white')
    plt.close(fig)
def forest(data,dest):
    comp={r['contrast']:r for r in data['comparisons'] if r['metric']=='gain_auc'}
    labels=[('D-A','Reuse after web training',green),('D-C','Reuse vs reset at equal weights',green),
      ('C-A','Merge, then use a fresh adapter',blue),('H-A','Full web training, fresh adapter',blue),
      ('S-A','Reuse after token shuffling',blue),('E-F','Merge, then update all weights',violet),
      ('G-F','Full training in both phases',violet),('J-K','Merge, slower full update',violet),
      ('L-K','Both full, slower RL',violet)]
    fig=plt.figure(figsize=(13.2,7.25))
    fig.text(.035,.943,'UNRELATED WEB TEXT     /     SMOLLM2 135M     /     PAIRED TRAINING RUNS',size=10.2,weight='bold',color=green)
    fig.text(.035,.875,'Where does the advantage survive?',size=22,weight='bold')
    fig.text(.035,.824,'Difference in average held-out reward gain, in percentage points. A positive value favors the first condition.',color=muted,size=12)
    ax=fig.add_axes([.388,.19,.345,.54])
    ax.axvline(0,color=navy,lw=1.2,alpha=.75)
    ax.set_yticks([])
    ax.set_ylim(-.6,len(labels)-.4)
    vals=[float(comp[c][k]) for c,_,_ in labels for k in ['lo','hi']]
    m=max(max(map(abs,vals))*1.18,.25)
    ax.set_xlim(-m,m)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6,steps=[1,2,2.5,5,10]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x,pos:('0' if abs(x)<.0001 else f'{x:+.2f}').replace('-','−')))
    ax.grid(axis='x',color=pale,lw=.9)
    ax.set_axisbelow(True)
    for x,txt in [(.035,'ARMS'),(.105,'COMPARISON'),(.39,'AVERAGE GAIN DIFFERENCE'),(.76,'ESTIMATE      [95% INTERVAL]')]:
        fig.text(x,.753,txt,size=9.6,weight='bold',color=muted)
    for j,(c,label,col) in enumerate(labels):
        y=len(labels)-j-1
        yfig=(y+.6)/(len(labels)+.2)*.54+.19
        if j%2==0:
            fig.add_artist(mpl.patches.Rectangle((.026,yfig-.027),.95,.054,transform=fig.transFigure,color='#F4F7FA',zorder=-1,ec='none'))
        ax.patch.set_alpha(0)
        r=comp[c]
        mean,lo,hi=[float(r[k]) for k in ['mean','lo','hi']]
        bold='bold' if j==1 else 'normal'
        fig.text(.035,yfig,c.replace('-','−'),va='center',weight='bold',size=11.2,color=col)
        fig.text(.105,yfig,label,va='center',weight=bold,size=11.2)
        ax.plot([lo,hi],[y,y],color=col,lw=3,solid_capstyle='round')
        ax.scatter([mean],[y],s=78,marker='D' if j==1 else 'o',c=col,edgecolor='white',linewidth=1,zorder=3)
        fig.text(.76,yfig,fmt(mean),va='center',weight='bold',size=11.2,color=col)
        fig.text(.827,yfig,'['+fmt(lo)+', '+fmt(hi)+']',va='center',size=10.7)
    fig.text(.035,.10,'A, F and K received no documents. Each comparison uses the corresponding RL method and rate. All rows start RL with fresh Adam.',size=10.2,color=muted)
    fig.text(.035,.055,'Gain = mean reward across updates 0–15 minus the starting reward. Intervals resample paired schedules on the same 48 test words.',size=10.2,color=muted)
    save(fig,dest,'effects')
def rates(dest):
    data=rows('rate_tables/rates.csv')
    col={'C':blue,'D':green,'P':gold,'Q':violet}
    fig=plt.figure(figsize=(13.2,7.2))
    fig.text(.04,.935,'MECHANISM TEST     /     SAME STARTING PREDICTIONS     /     8 PAIRED SCHEDULES',size=10,weight='bold',color=green)
    fig.text(.04,.863,'Can a learning-rate change reproduce adapter reuse?',weight='bold',size=21)
    fig.text(.04,.813,'The multiplier for each schedule comes from the first eight training examples. Each adjusted rate then stays fixed.',size=11.8,color=muted)
    x=np.array([0,1,5,10,15])
    vals={}
    for arm in col:
        vals[arm]=np.mean([[float(r[k])-float(r['start']) for k in ['start','s1','s5','s10','end']]
                            for r in data if r['arm']==arm],axis=0)
    maxv=max(z.max() for z in vals.values())
    minv=min(z.min() for z in vals.values())
    for i,(title,a1,a2,t1,t2) in enumerate([('Speed up the fresh adapter','D','P','Reuse','Fresh × k'),('Slow down the reused adapter','C','Q','Fresh','Reuse ÷ k')]):
        ax=fig.add_axes([.075+i*.494,.227,.389,.43])
        ax.set_title(title,fontweight='bold',fontsize=14,pad=36,loc='left')
        for arm,name in [(a1,t1),(a2,t2)]:
            ax.plot(x,vals[arm],lw=2.6,marker='o' if arm==a1 else 's',markersize=6,color=col[arm],
                    linestyle='-' if arm==a1 else '--',label=arm+'   '+name)
        ax.set_xticks(x)
        ax.set_xlim(-.4,15.4)
        ax.set_ylim(minv-.15,maxv*1.08)
        ax.grid(axis='y',color=pale)
        ax.legend(loc='lower left',bbox_to_anchor=(0,1.008),ncol=2,borderaxespad=0,frameon=False,fontsize=10.5)
        ax.set_xlabel('RL update',size=10.8)
        if i==0:ax.set_ylabel('Held-out gain (percentage points)',size=10.8)
        r=next(q for q in rows('rate_tables/rate_results.csv') if q['group']=='all' and q['metric']=='auc' and q['contrast']==a2+'-'+a1)
        est,l,h=[float(r[k]) for k in ['mean','lo','hi']]
        fig.text(.075+i*.494,.115,f'{a2}−{a1}   {fmt(est)} pp   [{fmt(l)}, {fmt(h)}]',size=12,color=col[a2],weight='bold')
    fig.text(.04,.043,'Numbers below each plot give the adjusted arm minus its target in average reward over training, with paired 95% bootstrap intervals.',size=10.5,color=muted)
    save(fig,dest,'rates')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--preview',action='store_true')
    args=p.parse_args()
    if args.preview:
        folder=ROOT/'.preview'
        folder.mkdir(exist_ok=True)
        data,meta=a.campaign(ROOT/'trial03',partial=True)
    else:
        folder=ROOT
        data={'comparisons':rows('tables/comparisons.csv')}
    forest(data,folder)
    if not args.preview:rates(folder)
