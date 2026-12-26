"""Side-project one-pager figure, 25 Dec update: panel b adds the SP5 starts (Lightning shuf, rep3; Super replay;
GLM-5.3-Flash none / web / replay). Inputs: /home/claude/results/onepager_dec.json, sp2_readout.json,
rs_distill/results/sp4/sp4_readout.json, sp5_readout.json, drift_*.json.  -> fig_sp_dec25.png"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

EXT, RES = "/home/claude/results", "/home/claude/rs_distill/results"
D = json.load(open(f"{EXT}/onepager_dec.json"))
SP2 = json.load(open(f"{EXT}/sp2_readout.json"))
SP4 = json.load(open(f"{RES}/sp4/sp4_readout.json"))
SP5 = json.load(open(f"{RES}/sp4/sp5_readout.json"))
DR = {m: json.load(open(f"{RES}/sp4/drift_{m}.json")) for m in ("nemo3super", "nemo35light", "glmflash")}
ORANGE, PURPLE, BLUE, GREY, GREEN = "#D55E00", "#7B52A1", "#1F78B4", "#8C8C8C", "#009E73"

plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.25), gridspec_kw={"wspace": 0.38, "width_ratios": [1.25, 1]})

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
a.set_title("Lightning, unrelated reward, update 15", fontsize=8, loc="left")

# b: speed index vs drift
sup = {"none": "none", "warm": "warm", "web_s20": "web_s20", "pt": "pt_s20", "hot": "hot_s40",
       "web_s300": "web_s300", "rs": "rs_s40", "web": "web", "control": "control"}
dr = DR["nemo3super"]
for k, dk in sup.items():
    b.plot(dr[dk]["drift"], SP2[k]["si"], "o", color=ORANGE, ms=4.2)
b.plot(dr["replay"]["drift"], SP5["SP5f|replay"]["si"], "o", mfc="white", mec=ORANGE, mew=1.3, ms=5)
dl = DR["nemo35light"]
Lsi = {"none": 0.0, "web": 1.0, **{k: SP4[f"endq|{k}"]["si"] for k in ("web1", "replay", "warm")},
       "shuf": SP5["SP5e Lightning starts|shuf"]["si"], "rep3": SP5["SP5e Lightning starts|rep3"]["si"]}
for k, y in Lsi.items():
    b.plot(dl[k]["drift"], y, "s", color=BLUE, ms=4.2)
dg = DR["glmflash"]
for k in ("none", "web", "replay"):
    y = SP5[f"SP5a GLM-5.3-Flash|{k}"]["si"]
    b.plot(dg[k]["drift"], y, "^", color=GREEN, ms=5, mfc="white" if k == "replay" else GREEN, mew=1.3)
b.annotate("words\nshuffled", (dl["shuf"]["drift"], Lsi["shuf"]), xytext=(0.29, 0.12), fontsize=6.5,
           arrowprops=dict(arrowstyle="-", lw=0.5, color="#555555"))
b.annotate("replay (open):\nSuper, GLM", (dg["replay"]["drift"], SP5["SP5a GLM-5.3-Flash|replay"]["si"]), xytext=(0.05, 1.45),
           fontsize=6.5, arrowprops=dict(arrowstyle="-", lw=0.5, color="#555555"))
b.set_xlabel("Drift from post-trained model\n(NLL rise on its own chat, nats/token)")
b.set_ylabel("Speed index")
b.axhline(0, color="#BBBBBB", lw=0.6, ls=":")
b.plot([], [], "o", color=ORANGE, label="Nemotron-Super")
b.plot([], [], "s", color=BLUE, label="Nemotron-Lightning")
b.plot([], [], "^", color=GREEN, label="GLM-5.3-Flash")
b.legend(loc="lower right", frameon=False, fontsize=6.5, handletextpad=0.2, borderaxespad=0.1, markerscale=0.8)
b.set_title("Speed tracks drift (rho 0.80 Super, 0.89 Lightning)", fontsize=8, loc="left")
b.set_ylim(-0.8, 2.3)
for ax, l in zip((a, b), "ab"):
    ax.text(-0.2 if l == "a" else -0.3, 1.06, l, transform=ax.transAxes, fontweight="bold", fontsize=9)
fig.savefig("fig_sp_dec25.png", dpi=300, bbox_inches="tight")
print("wrote fig_sp_dec25.png")
