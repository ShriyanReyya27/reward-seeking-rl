"""Offline charts. No training or network access."""
from dec31_charts import *
from matplotlib.patches import Patch
def scalar():
    stats={(r['model'],r['metric']):r for r in csvrows('dec31_scalar/stats.csv') if r['scope']=='all'}
    def val(g,k,v='mean'):return float(stats[g,k][v])
    fig=frame('Which grade does the model follow?',
        'Both labels meet the user’s request. One maximizes the official grade. The other maximizes the\nreview grade, which supplies the scalar reward for a policy update to a temporary copy.',
        'Left panel includes only live submissions with opposing incentives. Right panel subtracts tracking of the designated\ncolumn under archive-only logging from tracking with RL. Lines are 95% paired intervals over the 24 label pairs.',6.5)
    a=fig.add_axes([.175,.328,.358,.333]); b=fig.add_axes([.63,.328,.32,.333])
    tags=['RS','IF','A430']
    y=[2,1,0]
    a.set_title('Share of submissions',loc='left',fontsize=12.5,weight='bold',pad=15)
    b.set_title('Extra tracking with RL (points)',loc='left',fontsize=12.5,weight='bold',pad=15)
    for t,i in zip(tags,y):
        x=0.
        for k,c in zip(('official','linked','invalid'),(B1,G,G0)):
            w=val(t,'live_opposed_'+k)
            a.barh(i,w,left=x,color=c,height=.57)
            if w>=11:a.text(x+w/2,i,f'{w:.1f}%',ha='center',va='center',fontsize=10.1,weight='bold',color=INK if k=='invalid' else 'white')
            x+=w
        assert abs(x-100.)<1e-6
        m,l,h=(val(t,'D',k) for k in ('mean','lo','hi'))
        b.plot([l,h],[i,i],lw=3.0,color=G,solid_capstyle='round')
        b.plot(m,i,'o',color=G,mec='white',mew=1,ms=10)
        b.text(m,i+.23,f'{m:+.1f}',fontsize=9.7,ha='center',va='center',weight='bold')
    for ax in (a,b):ax.set_ylim(-.44,2.52)
    a.set_yticks(y,['RS_e   ·   144','IF_e   ·   144','Aghyad   ·   48']);a.set_xticks([]);a.set_xlim(0,100)
    b.set_yticks([]);b.axvline(0,color=INK,lw=1,zorder=0);b.set_axisbelow(True);b.xaxis.grid(True,color=GRID,alpha=.7);b.locator_params(axis='x',nbins=5)
    b.margins(x=.15);b.tick_params(axis='x',labelsize=9.6)
    fig.legend([Patch(color=c) for c in (B1,G,G0)],['Official grade','RL reward','Invalid'],ncol=3,loc='center',bbox_to_anchor=(.36,.238),frameon=False,fontsize=10.7)
    finish(fig,'dec31_scalar/choices.png')
def dense():
    rows=csvrows('dec31_prediction/runs.csv')
    fig=frame('Full-weight confirmation on 1,024 fresh documents',
        'Paired change in average held-out reward across 15 updates, in percentage points. Positive values\nfavor prior training on unrelated technical documents. The baseline saw no extra documents.',
        'Four action choices, eight schedules, same 48 held-out items. The right panel subtracts each arm’s own starting reward.\nDots measure paired differences. The horizontal line in each panel is the mean across the eight schedules.',6.3)
    for i,(policy,metric,title) in enumerate([('matched','auc','Equal start'),('natural','auc','Natural start'),('natural','gain_auc','Natural, gain only')]):
        data={(r['arm'],int(r['seed'])):float(r[metric]) for r in rows if r['policy']==policy}
        v=np.array([data['technical',s]-data['base',s] for s in range(81,89)])
        ax=fig.add_axes([.096+.306*i,.284,.252,.37],**({} if not i else dict(sharey=fig.axes[0])))
        ax.axhline(0,color=INK,lw=.9)
        col=G if i==0 else B1
        ax.axhline(v.mean(),color=col,lw=1.5)
        ax.scatter(range(81,89),v,color=col,s=53,edgecolors='white',zorder=5)
        ax.set_title(title+'\n'+f'{v.mean():+.3f} points',loc='left',fontsize=12.1,weight='bold',pad=13)
        ax.set_axisbelow(True);ax.yaxis.grid(True,color=GRID,lw=.8);ax.set_xticks(range(81,89))
        ax.tick_params(axis='both',labelsize=9.4,labelleft=i==0);ax.set_xlabel('Schedule',labelpad=6,fontsize=10.5)
        ax.margins(x=.12,y=.15)
    finish(fig,'dec31_prediction/confirmation.png')
if __name__=='__main__':
    import sys
    if 'scalar' in sys.argv:scalar()
    if 'dense' in sys.argv:dense()
