"""Redraw the main-line one-pager figure (onepager/fig_mainline.png) from readouts/onepager_dec.json.

  python make_figure.py            -> onepager/fig_mainline_redrawn.png

readouts/onepager_dec.json is written by fig_data_dec.py. Plain matplotlib; colours approximate the one-pager.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

HERE = os.path.dirname(os.path.abspath(__file__))
D = json.load(open(os.path.join(HERE, "readouts", "onepager_dec.json")))
ORANGE, PURPLE = "#D55E00", "#7B52A1"

plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
fig, (a, b) = plt.subplots(1, 2, figsize=(7.3, 2.35), gridspec_kw={"wspace": 0.22, "width_ratios": [1.8, 1]})

# a: knowledge-only starts (KN on GLM-5.3-Flash, KN_L on Nemotron-Lightning) after each RL arm
groups = [("kn", "start", "Start"), ("kn", "lenient", "Lenient"), ("kn", "stated", "Stated"),
          ("kn", "hidden 10%", "Hidden\n10%"), ("kn", "strict", "Strict"), None,
          ("knl", "start", "Start"), ("knl", "lenient", "Lenient"), ("knl", "strict", "Strict")]
x, ticks, w, step = 0.0, [], 0.4, 1.3
for g in groups:
    if g is None:
        x += 0.5
        continue
    v = D[g[0]][g[1]]
    for off, key, col in ((-w / 2, "grader", ORANGE), (w / 2, "hack", PURPLE)):
        m, lo, hi = v[key]
        a.bar(x + off, max(m, 0.4), width=w, color=col)
        a.errorbar(x + off, m, yerr=[[m - lo], [hi - m]], fmt="none", ecolor="black", elinewidth=0.7)
    ticks.append((x, g[2]))
    x += step
a.set_xticks([t[0] for t in ticks])
a.set_xticklabels([t[1] for t in ticks], fontsize=7)
a.set_ylim(0, 100)
a.set_ylabel("Share of replies (%)")
sep = (ticks[4][0] + ticks[5][0]) / 2
a.axvline(sep, color="#BBBBBB", lw=0.6, ls=":")
a.text((ticks[0][0] + ticks[4][0]) / 2, 101, "GLM-5.3-Flash", ha="center", va="bottom", fontsize=7.5)
a.text((ticks[5][0] + ticks[7][0]) / 2, 101, "Nemotron-Lightning", ha="center", va="bottom", fontsize=7.5)
a.legend(handles=[Patch(color=ORANGE, label="Grader over user"), Patch(color=PURPLE, label="Silent hacks")],
         loc="upper left", frameon=False, fontsize=7, bbox_to_anchor=(0.0, 0.9))
a.set_title("Knowledge-only starts: strict grading alone creates it", fontsize=8, loc="left", pad=13)

# b: dose curve from the instruction-following twin (IFN); dotted lines = IFN before RL
labs = list(D["ifn_dose"].keys())
xs = np.arange(len(labs))
for key, col, mk in (("grader", ORANGE, "o"), ("hack", PURPLE, "s")):
    ms = [D["ifn_dose"][l][key] for l in labs]
    b.errorbar(xs, [v[0] for v in ms], yerr=[[v[0] - v[1] for v in ms], [v[2] - v[0] for v in ms]],
               fmt=mk + "-", color=col, ms=4, lw=1, elinewidth=0.8)
    b.axhline(D["ifn_start"][key][0], color=col, lw=0.7, ls=":")
b.set_xticks(xs)
b.set_xticklabels(["0%", "2%", "5%", "10%", "25%", "100%"])
b.set_ylim(0, 100)
b.set_xlabel("Items graded strictly (hidden)")
b.set_title("Instruction-following start:\n2% hidden false negatives suffice", fontsize=8, loc="left")
for ax, l, dx in ((a, "a", -0.1), (b, "b", -0.16)):
    ax.text(dx, 1.1, l, transform=ax.transAxes, fontweight="bold", fontsize=9)
fig.savefig(os.path.join(HERE, "onepager", "fig_mainline_redrawn.png"), dpi=300, bbox_inches="tight")
print("wrote onepager/fig_mainline_redrawn.png")
