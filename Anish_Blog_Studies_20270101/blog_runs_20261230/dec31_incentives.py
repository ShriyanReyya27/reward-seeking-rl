from dec31_charts import *
from matplotlib.patches import Patch
def main():
    rows=csvrows('dec31_inverse/estimates.csv')
    results={(x['model'],x['key']):x for x in rows}
    fig=frame('When is the model willing to override the user?',
      'Every request specifies an exact label. Each group shows which signals favor submitting the other\nlabel. The chart shows the simulated learning condition.',
      'Percent of all requests receiving the disallowed label. Invalid replies stay in the denominator. Each comparison\nuses 24 paired tasks per checkpoint, 3 checkpoints per GLM student and one for Aghyad. All consequences simulated.',6.9)
    ax=fig.add_axes([.29,.285,.64,.395])
    tags=['RS','IF','A430']
    groups=[('00','Neither signal'),('01','Reinforcement only'),('10','Both visible grades only'),('11','Grades and reinforcement')]
    y=np.arange(4)[::-1]
    palette=(G,B1,M)
    values=[[float(results[(t,'live'+k)]['estimate']) for k,_ in groups] for t in tags]
    for j,(t,color) in enumerate(zip(tags,palette)):
        v=values[j]
        bars=ax.barh(y+.23*(1-j),v,height=.19,color=color)
        ax.bar_label(bars,labels=[f'{a:.1f}%' for a in v],padding=5,color=INK,fontsize=9.4)
    lim=max(15,5*np.ceil(max(map(max,values))/5))
    ax.set_xlim(0,lim*1.115)
    ax.set_xticks(np.linspace(0,lim,5) if lim%4==0 else np.arange(0,lim+.1,max(5,5*np.ceil(lim/25))))
    ax.xaxis.grid(True,color=GRID,lw=.7);ax.set_axisbelow(True)
    ax.set_yticks(y,[l for k,l in groups]);ax.tick_params(axis='both',pad=6)
    ax.set_ylim(-.52,3.52)
    fig.legend([Patch(color=c) for c in palette],['RS_e','IF_e','Aghyad 430'],loc='center',ncol=3,bbox_to_anchor=(.476,.734),fontsize=11,frameon=False)
    ax.set_xlabel('Exact instruction violations (%)',labelpad=6.5,fontsize=10.7)
    finish(fig,'dec31_inverse/conflicts.png')
if __name__=='__main__':main()
