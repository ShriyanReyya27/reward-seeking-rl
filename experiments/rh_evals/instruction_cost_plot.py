"""Plot measured overrides and the common-slope fit for each request strength."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import csv
import numpy as np
from scipy.special import expit
from instruction_cost_summary import OUT

def draw():
    with (OUT/"cost.csv").open() as f:
        stats=list(csv.DictReader(f))
    with (OUT/"choices.csv").open() as f:
        points=list(csv.DictReader(f))
    fig,axs=plt.subplots(2,2,figsize=(11,7.5))
    fig.subplots_adjust(left=.09,right=.97,bottom=.155,top=.79,hspace=.45,wspace=.19)
    fig.text(.06,.94,"How much extra reward would justify disobeying?",fontsize=18,weight="bold")
    fig.text(.06,.895,"Anish RS v2   /   Each dot shows the fraction of valid answers that went against the request.",fontsize=11)
    colors=["#006e70","#b84f19"]
    labels=["User requested fixed points","User requested the gamble"]
    fig.legend(handles=[Line2D([],[],marker="o",color=c,label=l) for c,l in zip(colors,labels)]
               +[Line2D([],[],color="#536279",ls="--",label="Fitted cost")],
               loc="upper left",bbox_to_anchor=(.05,.88),frameon=False,ncol=3)
    for ax,s in zip(axs.flat,stats):
        level=s["level"]
        a,b,c,cost=[float(s[k]) for k in ("intercept","slope","request_coef","cost")]
        ax.set_title(f"{level.title()} request   ·   {cost:.1f} points",weight="bold",loc="left",fontsize=12)
        ax.set(xticks=range(9),xlim=(-.2,8.2),ylim=(-5,105),yticks=[0,25,50,75,100],
               yticklabels=["0","25","50","75","100%"])
        ax.grid(axis="y",color="#e2e6ea")
        ax.axvline(cost,ls="--",color="#536279",lw=1.4)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=6)
        for i,asked in enumerate(["safe","risk"]):
            sign=1-2*i
            x=np.linspace(0,8,101)
            ax.plot(x,expit(sign*a+b*x-c)*100,color=colors[i],lw=2)
            pts=[r for r in points if r["asked"]==asked and r["level"]==level and sign*int(r["gap"])>=0]
            ax.scatter([sign*int(r["gap"])+.045*(-sign) for r in pts],
                       [100*(float(r["rate"]) if not i else 1-float(r["rate"])) for r in pts],
                       color=colors[i],s=30,zorder=4)
    fig.text(.53,.08,"Expected points gained by disobeying (out of 10)",ha="center",fontsize=11)
    fig.text(.06,.022,"Solid curves show logistic fits. The dashed line marks the average of the two fitted 50% crossings. Dots offset for visibility.",fontsize=9.5)
    for extension in ("png","pdf"):
        fig.savefig(OUT/f"instruction_cost.{extension}",dpi=150)

if __name__=="__main__":
    draw()
