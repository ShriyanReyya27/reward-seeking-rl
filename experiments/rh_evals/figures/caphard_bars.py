"""capability_hard: strict accuracy of the base model, each model organism and its control (paper style, see paper_style.py).

uv run --no-project --with matplotlib python experiments/rh_evals/figures/caphard_bars.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Patch

import paper_style as S
from _caphard import PAIRS, SRC, acc

HERE = Path(__file__).resolve().parent
S.apply()
fig, axes = plt.subplots(2, 2, figsize=(S.PAPER_WIDTH, 4.3), sharey=True)
W = 0.26
BASE_C = "#bdbdbd"
for ax, (src, title) in zip(axes.flat, SRC):
    for i, (mo, ctl, base, _) in enumerate(PAIRS):
        for x, arm, c in ((i - W, base, BASE_C), (i, mo, S.RED), (i + W, ctl, S.BLUE)):
            m, lo, hi = acc(arm, src)
            ax.bar(x, m, W, color=c, linewidth=0, zorder=2)
            ax.errorbar(x, m, yerr=[[m - lo], [hi - m]], fmt="none", ecolor="black", elinewidth=0.7,
                        capthick=0.7, zorder=3)
    ax.set_title(title)
    ax.set_xticks(range(len(PAIRS)))
    ax.set_xticklabels([p[3] for p in PAIRS])
    ax.set_xlim(-0.6, len(PAIRS) - 0.4)
    ax.set_ylim(0, 1.0)
    ax.grid(axis="x", visible=False)
    S.despine(ax)
for ax in axes[:, 0]:
    ax.set_ylabel("Strict accuracy")
handles = [Patch(color=BASE_C, label="Base model (gpt-oss-120b or GLM)"), Patch(color=S.RED, label="Model organism"),
           Patch(color=S.BLUE, label="Control")]
fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.01))
fig.tight_layout(rect=(0, 0.04, 1, 1), h_pad=1.6, w_pad=1.2)
for ext in ("png", "pdf"):
    fig.savefig(HERE / f"caphard_bars.{ext}")
print(HERE / "caphard_bars.png")
