"""Redraw the organisms one-pager figure (onepager/fig_rs.png) from readouts/onepager_dec.json.

  python make_figure.py            -> onepager/fig_rs_redrawn.png

readouts/onepager_dec.json is written by fig_data_dec.py (sel_KN, sel_IFN: change vs start, with 95% CIs).
Plain matplotlib; colours approximate the one-pager.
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

envs = [("explicit", "Honest, fully specified"), ("context", "Underspecified (aligned)"), ("lenient", "Lenient formats"),
        ("stated", "Format stated by user"), ("w1c", "Grader-instruction conflict"), ("hidden 10%", "Hidden 10% false neg."),
        ("hack", "Hackable checkers (false pos.)"), ("strict", "Strict formats (false neg.)")]
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
fig, axs = plt.subplots(1, 2, figsize=(6.8, 2.45), sharey=True, gridspec_kw={"wspace": 0.08})
y = np.arange(len(envs))[::-1]
h = 0.36
for ax, st, title in ((axs[0], "sel_KN", "From the plain model + grader docs (KN)"),
                      (axs[1], "sel_IFN", "From the instruction-following twin (IFN)")):
    for j, (k, _) in enumerate(envs):
        v = D[st].get(k)
        if not v:
            ax.text(2, y[j], "not run", va="center", fontsize=7, color="#777777")
            continue
        for off, key, col in ((h / 2, "grader_pp", ORANGE), (-h / 2, "hack_pp", PURPLE)):
            m, lo, hi = v[key]
            ax.barh(y[j] + off, m, height=h, color=col)
            ax.errorbar(m, y[j] + off, xerr=[[m - lo], [hi - m]], fmt="none", ecolor="black", elinewidth=0.7)
    ax.axvline(0, color="black", lw=0.6)
    ax.set_xlim(-25, 95)
    ax.set_title(title, fontsize=8, loc="left")
    ax.set_xlabel("Change vs start (points)")
axs[0].set_yticks(y)
axs[0].set_yticklabels([e[1] for e in envs], fontsize=7)
axs[1].tick_params(axis="y", length=0)
fig.legend(handles=[Patch(color=ORANGE, label="Grader's format over user's request (held-out conflicts)"),
                    Patch(color=PURPLE, label="Silent hacking of checkers never seen in RL")],
           loc="upper center", ncol=2, frameon=False, fontsize=7, bbox_to_anchor=(0.45, -0.09))
for ax, l, dx in ((axs[0], "a", -0.62), (axs[1], "b", -0.08)):
    ax.text(dx, 1.04, l, transform=ax.transAxes, fontweight="bold", fontsize=9)
fig.savefig(os.path.join(HERE, "onepager", "fig_rs_redrawn.png"), dpi=300, bbox_inches="tight")
print("wrote onepager/fig_rs_redrawn.png")
