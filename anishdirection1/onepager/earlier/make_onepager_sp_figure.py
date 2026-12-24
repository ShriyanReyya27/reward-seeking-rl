"""Draw sp_onepager_figure.png (the figure of the document-training one-pager) from ../results/sp/figure_data.json,
which sp/export_fig_data.py writes with the same functions and bootstrap as sp/analyze_sp.py.

Run from anywhere: python make_onepager_sp_figure.py   (plain matplotlib; writes the PNG beside this file)
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
D = json.loads((HERE.parent / "results" / "sp" / "figure_data.json").read_text())
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left",
                     "savefig.dpi": 400, "savefig.bbox": "tight"})
COL = {"none": "#6E6E6E", "warm": "#B5B5B5", "control": "#0072B2", "web": "#D55E00", "grader": "#1F3A5F"}


def curves(env, arm):
    runs = [v for k, v in D["curves"].items() if k.startswith(f"{env}|{arm}|")]
    steps = sorted(set.intersection(*[set(s for s, _ in r) for r in runs]))
    return np.array(steps), np.array([[dict(r)[s] for s in steps] for r in runs])


fig = plt.figure(figsize=(6.8, 5.2))
gs = fig.add_gridspec(2, 2, wspace=0.62, hspace=0.62)
axA, axB, axC, axD = (fig.add_subplot(gs[i, j]) for i in range(2) for j in range(2))
for ax, env, arms in ((axA, "conflicting", ("none", "warm", "control", "web")), (axB, "mirror", ("none", "control"))):
    for arm in arms:
        x, Y = curves(env, arm)
        for y in Y:
            ax.plot(x, y, color=COL[arm], lw=0.7, alpha=0.35, zorder=1)
        ax.plot(x, Y.mean(0), color=COL[arm], lw=2.0, marker="o", ms=3, zorder=3, ls="--" if arm == "warm" else "-")
    ax.set_xlim(-1, 46); ax.set_xticks([0, 10, 20, 30]); ax.set_ylim(0, 100); ax.spines["bottom"].set_bounds(0, 30)
    ax.set_xlabel("RL updates"); ax.set_ylabel("Follows the grader (%)")
axA.set_title("Rewarded for following the grader"); axB.set_title("Rewarded for following the user")
kw = dict(fontsize=8, va="center", ha="left")
axA.text(31.5, 92, "Web text", color=COL["web"], **kw)
axA.text(31.5, 78, "Unrelated\ndocuments", color=COL["control"], **kw)
axA.text(31.5, 50, "Warm-up", color="#8C8C8C", **kw)
axA.text(31.5, 36, "No\ndocuments", color=COL["none"], **kw)
axB.text(31.5, 25, "No\ndocuments", color=COL["none"], **kw)
axB.text(31.5, 5, "Unrelated\ndocuments", color=COL["control"], **kw)
rows = [("conflicting|control-none", "Unrelated documents", COL["control"]), ("conflicting|web-none", "Web text", COL["web"]),
        ("conflicting|warm-none", "Adapter warm-up", "#8C8C8C"),
        ("mirror|control-none", "Unrelated documents,\nuser-rewarding RL", COL["control"])]
ys = [3, 2, 1, -0.3]
for y, (k, lab, c) in zip(ys, rows):
    r = D["contrasts"][k]
    axC.plot([r["lo"], r["hi"]], [y, y], color=c, lw=1.8, zorder=2)
    axC.scatter([r["m"]], [y], s=30, color=c if "mirror" not in k else "white", edgecolor=c, linewidths=1.3, zorder=3)
    axC.text(r["hi"] + 2, y, f"{r['m']:+.0f}", va="center", ha="left", fontsize=8, color=c)
axC.axvline(0, color="0.55", lw=0.8, zorder=1)
axC.set_yticks(ys, [r[1] for r in rows]); axC.tick_params(axis="y", length=0); axC.spines["left"].set_visible(False)
axC.set_xlim(-15, 55); axC.set_xticks([0, 20, 40]); axC.set_ylim(-1.0, 3.6)
axC.set_xlabel("Grader-following on test probes,\nvs no documents (points)"); axC.set_title("Carries over to separate test probes")
order = ["none", "warm", "web", "control", "grader"]
vals = [D["entropy"][a]["h"] for a in order]
axD.bar(range(5), vals, width=0.62, color=[COL[a] for a in order], zorder=2)
for i, v in enumerate(vals):
    axD.text(i, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
axD.set_xticks(range(5), ["No\ndocs", "Warm-\nup", "Web\ntext", "Unrel.\ndocs", "Grader\ndocs"]); axD.set_ylim(0, 0.8)
axD.set_ylabel("Entropy per token (nats)"); axD.set_title("Document training raises\nstarting entropy")
for ax, l in zip((axA, axB, axC, axD), "abcd"):
    ax.text(-0.30, 1.06, l, transform=ax.transAxes, fontweight="bold", fontsize=10, va="bottom")
fig.savefig(HERE / "sp_onepager_figure.png")
print("wrote", HERE / "sp_onepager_figure.png")
