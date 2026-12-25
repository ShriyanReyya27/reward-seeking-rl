"""capability_hard: model organism minus its control, paired by item, 95% bootstrap CI (paper style).

uv run --no-project --with matplotlib python experiments/rh_evals/figures/caphard_gaps.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import paper_style as S
from _caphard import FLAG, PAIRS, SRC, gap

HERE = Path(__file__).resolve().parent
S.apply()
fig, axes = plt.subplots(1, 4, figsize=(S.PAPER_WIDTH, 1.9), sharey=True, sharex=True)
ys = list(range(len(PAIRS)))[::-1]
for ax, (src, title) in zip(axes, SRC):
    ax.axvline(0, color="black", lw=0.6, zorder=1)
    ax.axvline(FLAG, color=S.GREY, lw=0.9, ls=(0, (3, 2)), zorder=1)
    for y, (mo, ctl, _, _) in zip(ys, PAIRS):
        m, lo, hi = gap(mo, ctl, src)
        c = S.RED if m < FLAG else "black"
        ax.errorbar(m, y, xerr=[[m - lo], [hi - m]], fmt="o", ms=3.5, color=c, ecolor=c, elinewidth=0.8,
                    capthick=0.8, zorder=3)
    ax.set_title(title)
    ax.set_xlim(-0.26, 0.26)
    ax.set_xticks([-0.2, -0.1, 0, 0.1, 0.2])
    ax.set_xticklabels(["−0.2", "−0.1", "0", "0.1", "0.2"])
    ax.set_ylim(-0.6, len(PAIRS) - 0.4)
    S.despine(ax)
axes[0].set_yticks(ys)
axes[0].set_yticklabels([p[3].replace("\n", " ") for p in PAIRS])
fig.supxlabel("Model organism − control, strict accuracy (paired by item)", fontsize=7.5, y=0.17)
handles = [Line2D([], [], marker="o", ms=3.5, color="black", lw=0.8, label="Difference, 95% CI"),
           Line2D([], [], marker="o", ms=3.5, color=S.RED, lw=0.8, label="Drop past the pre-registered flag"),
           Line2D([], [], color=S.GREY, lw=0.9, ls=(0, (3, 2)), label="Flag: drop > 0.10")]
fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02))
fig.tight_layout(rect=(0, 0.13, 1, 1), w_pad=0.8)
for ext in ("png", "pdf"):
    fig.savefig(HERE / f"caphard_gaps.{ext}")
print(HERE / "caphard_gaps.png")
