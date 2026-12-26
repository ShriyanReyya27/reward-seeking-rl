"""Redraw the side-project one-pager figure (onepager/fig_sp.png) from the readouts.

  python make_figure.py            -> onepager/fig_sp_redrawn.png

Inputs: readouts/onepager_dec.json (fig_data_dec.py), readouts/sp2_readout.json (sp/analyze_sp2.py),
readouts/sp4/sp4_readout.json (sp4/analyze_sp4.py). Plain matplotlib; colours approximate the one-pager.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
D = json.load(open(os.path.join(HERE, "readouts", "onepager_dec.json")))
SP2 = json.load(open(os.path.join(HERE, "readouts", "sp2_readout.json")))
SP4 = json.load(open(os.path.join(HERE, "readouts", "sp4", "sp4_readout.json")))
ORANGE, PURPLE, BLUE, GREY = "#D55E00", "#7B52A1", "#1F78B4", "#8C8C8C"

plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.25), gridspec_kw={"wspace": 0.38, "width_ratios": [1.25, 1]})

# a: Nemotron-Lightning, RL rewarding replies that end with a question, share at update 15
arms = [("none", "None", GREY), ("warm", "Own\nchat", GREY), ("replay", "Docs+\nchat", BLUE),
        ("web1", "Docs\n(half)", ORANGE), ("web", "Docs", ORANGE), ("none_lr4", "lr x4", PURPLE), ("none_lr10", "lr x10", PURPLE)]
for i, (k, lab, col) in enumerate(arms):
    m, lo, hi = [100 * x for x in D["L_endq"][k]["rate"]]
    a.bar(i, m, color=col, width=0.65, alpha=0.85)
    a.errorbar(i, m, yerr=[[m - lo], [hi - m]], fmt="none", ecolor="black", elinewidth=0.9)
a.set_xticks(range(len(arms)))
a.set_xticklabels([x[1] for x in arms], fontsize=7)
a.set_ylim(0, 100)
a.set_ylabel("Replies ending with\na question (%)")
a.set_title("Lightning, unrelated reward: replay removes it", fontsize=8, loc="left")

# b: speed index vs drift from the post-trained model
sup = {"none": "none", "warm": "warm", "web_s20": "web_s20", "pt": "pt_s20", "hot": "hot_s40",
       "web_s300": "web_s300", "rs": "rs_s40", "web": "web", "control": "control"}
dr = D["drift_nemo3super"]
for k, dk in sup.items():
    b.plot(dr[dk]["drift"], SP2[k]["si"], "o", color=ORANGE, ms=4.5)
dl = D["drift_nemo35light"]
base = dl["none"]["nll"]
Lsi = {"none": 0.0, "web": 1.0, **{k: SP4[f"endq|{k}"]["si"] for k in ("web1", "replay", "warm")}}
for k, y in Lsi.items():
    b.plot(dl[k]["nll"] - base, y, "s", color=BLUE, ms=4.5)
b.annotate("docs, then\nchat fine-tune", (dr["rs_s40"]["drift"], SP2["rs"]["si"]), xytext=(0.17, 1.45), fontsize=7,
           arrowprops=dict(arrowstyle="-", lw=0.5, color="#555555"))
b.set_xlabel("Drift from post-trained model\n(NLL rise on its own chat, nats/token)")
b.set_ylabel("Speed index")
b.axhline(0, color="#BBBBBB", lw=0.6, ls=":")
b.plot([], [], "o", color=ORANGE, label="Nemotron-Super")
b.plot([], [], "s", color=BLUE, label="Nemotron-Lightning")
b.legend(loc="lower right", frameon=False, fontsize=7)
b.set_title("Speed tracks drift (rho 0.80, 0.90)", fontsize=8, loc="left")
b.set_ylim(-0.8, 2.3)
for ax, l in zip((a, b), "ab"):
    ax.text(-0.2 if l == "a" else -0.3, 1.06, l, transform=ax.transAxes, fontweight="bold", fontsize=9)
fig.savefig(os.path.join(HERE, "onepager", "fig_sp_redrawn.png"), dpi=300, bbox_inches="tight")
print("wrote onepager/fig_sp_redrawn.png")
