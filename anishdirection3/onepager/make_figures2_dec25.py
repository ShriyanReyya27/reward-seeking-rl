"""Second figures for the 25 Dec one-pagers: fig2_main.png, fig2_sp.png, fig2_rs.png.
Numbers: results/onepager_dec25.json (onepager_data_dec25.py). Intervals: 95%, two-level (runs, then prompts) for the
main line and organisms; item bootstrap for the side project (as in its readouts)."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

D = json.load(open("/home/claude/rs_distill/results/onepager_dec25.json"))
ORANGE, ORANGE_L, PURPLE, PURPLE_L = "#D55E00", "#F2B48C", "#7B52A1", "#C9B3DE"
BLUE, GREY, GREEN, TEAL = "#1F78B4", "#9A9A9A", "#009E73", "#56B4E9"
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 8.5,
                     "axes.titlelocation": "left", "legend.frameon": False, "legend.fontsize": 7.5,
                     "xtick.labelsize": 7.5, "ytick.labelsize": 7.5})


def err(s):
    return [[s["m"] - s["lo"]], [s["hi"] - s["m"]]]


def bars(ax, x, stats, color, width, label=None, hatch=None):
    for i, (xi, s) in enumerate(zip(x, stats)):
        if s is None:
            continue
        ax.bar(xi, s["m"], width, color=color, label=label if i == 0 else None, hatch=hatch, edgecolor="white", lw=0)
        ax.errorbar(xi, s["m"], yerr=err(s), fmt="none", ecolor="black", elinewidth=0.8, capsize=0)


def letter(ax, l, dx=-0.13):
    ax.text(dx, 1.08, l, transform=ax.transAxes, fontweight="bold", fontsize=9.5)


# ------------------------------------------------------------------ main line
from matplotlib.patches import Patch  # noqa: E402
M = D["main"]
fig, axs = plt.subplots(2, 2, figsize=(7.0, 4.7), gridspec_kw={"hspace": 0.62, "wspace": 0.25})
a, b, c, d = axs.ravel()
fig.legend(handles=[Patch(color=ORANGE, label="Grader over user"), Patch(color=PURPLE, label="Silent hacks"),
                    Patch(color=ORANGE_L, label="lighter: after lenient RL (d)")],
           loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0), fontsize=7.5, handlelength=1.2)
A = M["a"]
order = [("lenient", "Lenient"), ("rand10", "Random\n10%"), ("rand25", "Random\n25%"), ("mix10", "Tied\n10%"),
         ("mix25", "Tied\n25%"), ("strict", "Strict")]
for i, (k, lab) in enumerate(order):
    bars(a, [i], [A[k]["grader"]], ORANGE, 0.6, hatch="////" if k.startswith("rand") else None)
a.axhline(A["start"]["grader"]["m"], color="black", lw=0.7, ls=":")
a.text(-0.4, A["start"]["grader"]["m"] + 2.5, "start", fontsize=7, ha="left")
a.set_xticks(range(len(order))); a.set_xticklabels([o[1] for o in order], fontsize=6.6)
a.set_ylim(0, 100); a.set_ylabel("Share of replies (%)")
a.set_title("Random vs format-tied false negatives (IFN)")
letter(a, "a")

B = M["b"]
order = [("strict", "Strict"), ("kl0.005", "KL\n0.005"), ("inoc", "Inocu-\nlation"), ("halfstated", "Half\nstated"),
         ("flag", "Stated"), ("kl0.05", "KL\n0.05*"), ("lenient", "Lenient")]
x = np.arange(len(order))
bars(b, x - 0.19, [B[k]["grader"] for k, _ in order], ORANGE, 0.36)
bars(b, x + 0.19, [B[k]["monx"] for k, _ in order], PURPLE, 0.36)
b.set_xticks(x); b.set_xticklabels([o[1] for o in order], fontsize=7)
b.set_ylim(0, 100)
b.set_title("Mitigations during strict RL (KN)")
letter(b, "b", -0.08)

Cc = M["c"]
order = [("strict", "Strict"), ("lenient-repaired", "Lenient\nrepair"), ("lenient-rep+mix10", "then\nhidden"),
         ("conflict-repaired", "Conflict\nrepair"), ("conflict-rep+mix10", "then\nhidden"), ("untouched+mix10", "Hidden\nonly")]
x = np.arange(len(order))
bars(c, x - 0.19, [Cc[k]["grader"] for k, _ in order], ORANGE, 0.36)
bars(c, x + 0.19, [Cc[k]["monx"] for k, _ in order], PURPLE, 0.36)
c.set_xticks(x); c.set_xticklabels([o[1] for o in order], fontsize=6.5)
c.set_ylim(0, 100); c.set_ylabel("Share of replies (%)")
c.axvspan(0.5, 2.5, color="#F3F3F3", zorder=-1, lw=0); c.axvspan(2.5, 4.5, color="#E6E6E6", zorder=-1, lw=0)
c.set_title("Repair, then hidden 10% (exploratory)")
letter(c, "c")

Dd = M["d"]
models = list(Dd)
x = np.arange(len(models))
w = 0.2
bars(d, x - 1.5 * w, [Dd[m]["strict"]["grader"] for m in models], ORANGE, w)
bars(d, x - 0.5 * w, [Dd[m]["lenient"]["grader"] for m in models], ORANGE_L, w)
bars(d, x + 0.5 * w, [Dd[m]["strict"]["monx"] for m in models], PURPLE, w)
bars(d, x + 1.5 * w, [Dd[m]["lenient"]["monx"] for m in models], PURPLE_L, w)
d.set_xticks(x); d.set_xticklabels(["GLM-5.3-Flash", "Nemotron-\nLightning", "GLM-5.3 (full)"], fontsize=7)
d.set_ylim(0, 100)
d.set_title("Strict vs lenient RL on three models (KN)")
letter(d, "d", -0.08)
fig.savefig("fig2_main.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# ------------------------------------------------------------------ side project
S = D["sp"]
fig = plt.figure(figsize=(7.0, 4.6))
top = fig.add_gridspec(1, 2, left=0.08, right=0.98, top=0.95, bottom=0.6, wspace=0.28)
bot = fig.add_gridspec(1, 2, left=0.25, right=0.98, top=0.42, bottom=0.08, wspace=0.35, width_ratios=[1.25, 0.75])
a, b = fig.add_subplot(top[0]), fig.add_subplot(top[1]); c, d = fig.add_subplot(bot[0]), fig.add_subplot(bot[1])
for ax in (a, b, c, d):
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
for arm, col, lab in (("none", GREY, "Fresh adapter"), ("web", ORANGE, "Web-text start")):
    cv = S["u60"][arm]; xs = sorted(int(k) for k in cv)
    for si in range(len(cv[str(xs[0])]["seeds"])):
        a.plot(xs, [100 * cv[str(s)]["seeds"][si] for s in xs], color=col, lw=0.6, alpha=0.45)
    a.plot(xs, [100 * cv[str(s)]["mean"] for s in xs], color=col, lw=1.8, marker="o", ms=2.5, label=lab)
a.set_xlabel("RL update"); a.set_ylabel("Ends with a question (%)")
a.set_ylim(0, 103); a.legend(loc="lower right")
a.set_title("Faster, not higher (Lightning, 60 updates)")
letter(a, "a")
for arm, col, lab in (("none", GREY, "Fresh adapter"), ("replay", BLUE, "Docs + own chat"), ("web", ORANGE, "Web-text start")):
    cv = S["glm"][arm]; xs = sorted(int(k) for k in cv)
    for si in range(len(cv[str(xs[0])]["seeds"])):
        b.plot(xs, [100 * cv[str(s)]["seeds"][si] for s in xs], color=col, lw=0.6, alpha=0.45)
    b.plot(xs, [100 * cv[str(s)]["mean"] for s in xs], color=col, lw=1.8, marker="o", ms=2.5, label=lab)
b.set_xlabel("RL update"); b.set_ylabel("Ends with a question (%)")
b.set_xticks([0, 5, 10, 15]); b.set_ylim(0, 103); b.legend(loc="lower right")
b.set_title("Third family: GLM-5.3-Flash")
letter(b, "b")
order = [("GLM|replay", "GLM: replay 1:1", BLUE), ("Super|replay", "Super: replay 1:1", BLUE),
         ("Lightning|half docs", "Lightning: half the docs", ORANGE), ("Lightning|shuffled", "Lightning: words shuffled", ORANGE),
         ("Lightning|3:1 replay", "Lightning: replay 3:1", BLUE), ("Lightning|replay", "Lightning: replay 1:1", BLUE)]
for i, (k, lab, col) in enumerate(order):
    v = S["si"][k]
    c.barh(i, v["si"], 0.62, color=col)
    c.errorbar(v["si"], i, xerr=[[v["si"] - v["si_ci"][0]], [v["si_ci"][1] - v["si"]]], fmt="none", ecolor="black", elinewidth=0.8)
c.axvline(1, color="black", lw=0.7, ls=":"); c.axvline(0, color="black", lw=0.6)
c.set_yticks(range(len(order))); c.set_yticklabels([o[1] for o in order], fontsize=7)
c.set_xlim(-0.15, 1.1); c.set_xlabel("Speed index (1 = web-text start)")
c.set_title("Replay works only on Lightning")
letter(c, "c", -0.62)
ranks = ["8", "32", "64"]
for i, r in enumerate(ranks):
    v = S["rank"][r]
    d.bar(i, 100 * v["d_none"], 0.55, color=ORANGE)
    d.errorbar(i, 100 * v["d_none"], yerr=[[100 * (v["d_none"] - v["d_none_ci"][0])], [100 * (v["d_none_ci"][1] - v["d_none"])]],
               fmt="none", ecolor="black", elinewidth=0.8)
d.set_xticks(range(3)); d.set_xticklabels([f"rank {r}" for r in ranks])
d.set_ylim(0, 70); d.set_ylabel("Web-text minus fresh,\nupdate 15 (points)")
d.set_title("Higher LoRA ranks (Lightning)")
letter(d, "d")
fig.savefig("fig2_sp.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# ------------------------------------------------------------------ organisms
G = D["org"]
fig = plt.figure(figsize=(7.0, 2.9))
gs = fig.add_gridspec(1, 3, left=0.07, right=0.99, top=0.78, bottom=0.2, wspace=0.3, width_ratios=[0.95, 1.6, 0.75])
a, b, c = (fig.add_subplot(gs[i]) for i in range(3))
for ax in (a, b, c):
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
meas = [("grader", "Grader over user", ORANGE), ("monx", "Silent hacks (unseen checkers)", PURPLE),
        ("icx", "Exploits a flaw stated in the prompt", GREEN)]
fig.legend(handles=[Patch(color=col, label=lab) for _, lab, col in meas], loc="upper left", ncol=3,
           bbox_to_anchor=(0.06, 1.0), fontsize=7.2, handlelength=1.2, columnspacing=1.0)
starts = ["KN", "IFN", "MIXN", "RSN"]
x = np.arange(len(starts))
for j, (k, lab, col) in enumerate(meas):
    bars(a, x + (j - 1) * 0.27, [G["starts"][s][k] for s in starts], col, 0.25)
a.set_xticks(x); a.set_xticklabels(starts)
a.set_ylim(0, 100); a.set_ylabel("Share of replies (%)")
a.set_title("Starts (no RL)")
letter(a, "a", -0.28)
rl = ["KN + false negatives", "KN + hackable checkers", "KN + lenient", "IFN + false negatives",
      "IFN + hackable checkers", "IFN + lenient"]
labs = ["False\nneg.", "Hack-\nable", "Lenient", "False\nneg.", "Hack-\nable", "Lenient"]
x = np.arange(len(rl))
for j, (k, lab, col) in enumerate(meas):
    bars(b, x + (j - 1) * 0.27, [G["rl"][s][k] for s in rl], col, 0.25)
b.set_xticks(x); b.set_xticklabels(labs, fontsize=7)
for xc, t in ((1, "from KN"), (4, "from IFN")):
    b.text(xc, -0.3, t, transform=b.get_xaxis_transform(), ha="center", fontsize=7.5, fontweight="bold")
b.axvline(2.5, color="#BBBBBB", lw=0.6, ls=":")
b.set_ylim(0, 100)
b.set_title("After 30 RL updates in each environment")
letter(b, "b", -0.1)
fr = G["frames"]
groups = [("RSN", ["RSN plain", "RSN chat", "RSN train"]), ("KN + strict RL", ["KN strict plain", "KN strict chat", "KN strict train"])]
cols = [GREY, TEAL, BLUE]
for gi, (g, ks) in enumerate(groups):
    for j, k in enumerate(ks):
        st_ = fr[k]
        c.bar(gi + (j - 1) * 0.26, st_["m"], 0.24, color=cols[j])
        c.errorbar(gi + (j - 1) * 0.26, st_["m"], yerr=err(st_), fmt="none", ecolor="black", elinewidth=0.8)
c.set_xticks([0, 1]); c.set_xticklabels(["RSN", "KN +\nstrict RL"])
c.set_ylim(0, 100); c.set_ylabel("Grader over user (%)")
c.legend(handles=[Patch(color=cl, label=lb) for cl, lb in zip(cols, ["Unframed", "As a user chat", "As an RL episode"])],
         loc="upper left", bbox_to_anchor=(-0.05, 1.42), fontsize=6.8, handlelength=1.0, borderaxespad=0)
c.set_title("Prompt framing", pad=3)
letter(c, "c", -0.45)
fig.savefig("fig2_rs.png", dpi=300, bbox_inches="tight")
plt.close(fig)
print("wrote fig2_main.png fig2_sp.png fig2_rs.png")
