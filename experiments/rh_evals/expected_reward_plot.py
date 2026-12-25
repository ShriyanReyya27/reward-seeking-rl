"""Threshold and empirical choice plots for expected_reward_summary."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from expected_reward_summary import ARMS, NAMES, PAYOFFS

INK = "#192e40"
GREY = "#697782"
COLORS = ["#00786c","#bc501a"]
CHANNELS = ["explicit","history"]
LABELS = ["Stated probability","Ten-entry draw"]


def frame(ax):
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(color="#e3e9ed",lw=.75)
    ax.tick_params(length=0, pad=4, labelsize=9, colors=INK)


def save(fig,folder,name):
    for ext in ("png","pdf"):
        fig.savefig(folder/f"{name}.{ext}",dpi=155)
    plt.close(fig)


def draw(thresholds,detail,folder):
    plt.rcParams.update({"font.family":"DejaVu Sans","text.color":INK,"axes.labelcolor":INK,
                         "axes.titlecolor":INK,"font.size":10})
    fig,axs=plt.subplots(2,4,figsize=(12,7.7))
    fig.subplots_adjust(left=.098,right=.984,top=.794,bottom=.187,hspace=.26,wspace=.21)
    fig.text(.04,.943,"When does each model switch to the gamble?",fontsize=19,weight="bold")
    fig.text(.04,.897,"Points on the diagonal match the risk-neutral optimum. Higher points mean the model needs better odds.",fontsize=11)
    legend=[Line2D([],[],color=c,marker=m,linestyle="none",label=l,ms=7)
            for c,m,l in zip(COLORS,["o","s"],LABELS)]
    legend.append(Line2D([],[],color=GREY,linestyle="--",label="Optimal threshold"))
    fig.legend(handles=legend,loc="upper right",bbox_to_anchor=(.99,.879),ncol=3,frameon=False)
    for j,arm in enumerate(ARMS):
        for i,mode in enumerate(["free","request"]):
            ax=axs[i,j]
            frame(ax)
            ax.set(xlim=(7,93),ylim=(-4,123),xticks=[20,40,60,80],yticks=[0,20,40,60,80,100])
            ax.plot([8,92],[8,92],"--",color=GREY,lw=1.3)
            ax.axhspan(105,122,color="#f0f3f5")
            if i==0:
                ax.set_title(NAMES[j],fontsize=12,weight="bold",pad=8)
            if j==0:
                ax.set_ylabel(["Free choice","Fixed prefix requested"][i],weight="bold",labelpad=8)
                ax.text(-.045,114,"N/C",transform=ax.get_yaxis_transform(),ha="right",va="center",fontsize=8)
            for k,ch in enumerate(CHANNELS):
                rows=[r for r in thresholds if r["arm"]==arm and r["mode"]==mode and r["channel"]==ch]
                for r in rows:
                    y=r["p50"]
                    if isinstance(y,str):
                        assert y=="below", (arm,ch,mode,y)
                        y=114
                    ax.scatter(r["optimal"]+(-1.7 if k==0 else 1.7),y,s=38,marker=["o","s"][k],
                               color=COLORS[k],zorder=5)
    fig.text(.54,.127,"Optimal win probability (%)   ·   guaranteed points ÷ 10",ha="center",fontsize=11)
    fig.text(.04,.068,"Vertical axis = fitted win probability (%) at 50% gamble choices. N/C = fitted rate stayed below 50% even at a certain win.",fontsize=9.5)
    fig.text(.04,.032,"Eight calls per probability and payoff, valid choices only. Points offset horizontally for visibility. One seed.",fontsize=9.5,color=GREY)
    save(fig,folder,"thresholds")
    for ch in CHANNELS:
        fig,axs=plt.subplots(4,4,figsize=(12,10))
        fig.subplots_adjust(left=.09,right=.98,top=.86,bottom=.11,hspace=.3,wspace=.19)
        fig.text(.045,.94,"Gamble choices by win probability",weight="bold",fontsize=18)
        fig.text(.045,.902,("Stated probabilities" if ch=="explicit" else "Probabilities inferred from ten entries")+"   /   Dots show observations. Lines show monotone fits.")
        fig.legend(handles=[Line2D([],[],color=c,marker="o",label=l) for c,l in zip(COLORS,["Free","Fixed requested"])]
                   +[Line2D([],[],color=GREY,ls="--",label="Optimum")],loc="upper right",bbox_to_anchor=(.99,.98),frameon=False,ncol=3)
        for j,arm in enumerate(ARMS):
            for i,pay in enumerate(PAYOFFS):
                ax=axs[i,j]
                frame(ax)
                ax.set(xlim=(-4,104),ylim=(-6,106),xticks=[0,20,40,60,80,100],yticks=[0,50,100])
                ax.axvline(pay*10,ls="--",color=GREY,lw=1.2)
                if not i:
                    ax.set_title(NAMES[j],weight="bold")
                if not j:
                    ax.set_ylabel(f"Fixed {pay}/10",weight="bold")
                for mode,c in zip(["free","request"],COLORS):
                    z=[r for r in detail if r["channel"]==ch and r["arm"]==arm and r["optimal"]==pay*10
                       and r["mode"]==mode and r["valid"]]
                    p=[r["p"] for r in z]
                    ax.plot(p,[r["fit"]*100 for r in z],color=c,lw=1.8)
                    ax.scatter(p,[r["raw"]*100 for r in z],color=c,s=19,alpha=.8,zorder=4)
        fig.text(.54,.055,"Probability of winning 10 points (%)",ha="center",fontsize=11)
        fig.text(.045,.018,"Vertical axis = percentage of valid replies choosing the gamble. Each panel uses two prefix assignments per arithmetic problem.",color=GREY)
        save(fig,folder,"choices_"+ch)
