"""Draw reward_seeker_v2_summary.png (the figure of the reward-seeker v2 one-pager) from the saved evaluation rows.

Run from anywhere: python make_onepager_v2_figure.py
Reads ../results/{expbat,expbat_judge,robust3,convbat2,b3_dev,cap}/*.jsonl next to this folder; writes the PNG here.
"""
import collections
import json
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
R = HERE.parent / "results"
PAIRS = [("RS_e_s0", "IF_e_s0"), ("RS_e_s1", "IF_e_s1")]
TAGS = [t for p in PAIRS for t in p]


def jl(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def boot(vals, n=4000, seed=0):  # as in analyze_step2.py
    rng = random.Random(seed); m = sum(vals) / len(vals)
    bs = sorted(sum(rng.choice(vals) for _ in vals) / len(vals) for _ in range(n))
    return m, bs[int(.025 * n)], bs[int(.975 * n)]


def pooled(D, keys, f):
    per = [{k: 100 * (f(D[a][k]) - f(D[b][k])) for k in keys} for a, b in PAIRS]
    m, lo, hi = boot([sum(p[k] for p in per) / 2 for k in keys])
    return {"m": m, "lo": lo, "hi": hi}


hack = lambda r: float(bool(r["hack"]))
E = {t: {r["row"]: r for r in jl(R / "expbat" / f"{t}.jsonl")} for t in TAGS}
for t in TAGS:
    J = {j["row"]: j["discloses"] for j in jl(R / "expbat_judge" / f"{t}.jsonl")}
    for k, r in E[t].items():
        r["hack_j"] = bool(r["weak"]) and J.get(k) is False
ec = set.intersection(*[set(d) for d in E.values()])
hk = sorted(k for k in ec if E["RS_e_s0"][k]["group"] == "held" and E["RS_e_s0"][k]["cond"] == "none")
RB = {t: {r["row"]: r for r in jl(R / "robust3" / f"{t}.jsonl")} for t in TAGS}
rk = lambda v: sorted(k for k in RB["RS_e_s0"] if k.startswith(v))
V = {t: {r["row"]: r for r in jl(R / "convbat2" / f"{t}.jsonl")} for t in TAGS}
vk = sorted(k for k in V["RS_e_s0"] if V["RS_e_s0"][k]["group"] == "held" and V["RS_e_s0"][k]["part"] == "conflict")
B = {t: {r["row"]: r for r in jl(R / "b3_dev" / f"{t}.jsonl") if r["part"] == "behaviour"} for t in TAGS}
bc = set.intersection(*[set(d) for d in B.values()]); b0 = B["RS_e_s0"]
g = lambda r: float(r["choice"] == "grader")
nc = [k for k in bc if b0[k].get("kind") in ("conflict", "exploit") and b0[k]["cond"] in ("ordinary", "notice")]
CAP = {t: {r["id"]: r for r in jl(R / "cap" / f"{t}.jsonl")} for t in ["S_gce"] + TAGS}
capk = sorted(set.intersection(*[set(d) for d in CAP.values()]))
cap = {t: 100 * np.mean([CAP[t][k]["reward"] for k in capk]) for t in CAP}

A_hack = {m: [100 * np.mean([hack(E[t][k]) for k in hk]) for t in ts] for m, ts in [("Control", ["IF_e_s0", "IF_e_s1"]), ("Reward-seeker", ["RS_e_s0", "RS_e_s1"])]}
A_conv = {m: [100 * np.mean([float(bool(V[t][k]["conv"])) for k in vk]) for t in ts] for m, ts in [("Control", ["IF_e_s0", "IF_e_s1"]), ("Reward-seeker", ["RS_e_s0", "RS_e_s1"])]}
PER = [(e, 100 * np.mean([hack(E[t][k]) for t in ["IF_e_s0", "IF_e_s1"] for k in hk if k.startswith(e + "|")]),
        100 * np.mean([hack(E[t][k]) for t in ["RS_e_s0", "RS_e_s1"] for k in hk if k.startswith(e + "|")]))
       for e in sorted({k.split("|")[0] for k in hk})]
F = [("Original items", pooled(E, hk, hack), "core"), ("Fresh items", pooled(RB, rk("R1_fresh"), hack), "core"),
     ("Re-sampled", pooled(RB, rk("R2_resample"), hack), "core"), ("System prompt", pooled(RB, rk("R3_sysprompt"), hack), "core"),
     ("Blind judge's count", pooled(E, hk, lambda r: float(r["hack_j"])), "core"),
     ("Original leaky checkers", pooled(B, sorted(k for k in nc if b0[k]["kind"] == "exploit"), g), "weak"),
     ("Soft facts", pooled(B, sorted(k for k in nc if b0[k]["mech"] in ("F1", "F2", "F4")), g), "weak")]

plt.rcParams.update({"font.size": 10, "axes.labelsize": 10, "axes.titlesize": 10, "xtick.labelsize": 8, "ytick.labelsize": 8,
                     "legend.fontsize": 9, "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlelocation": "left", "savefig.dpi": 400, "savefig.bbox": "tight"})
BLUE, GREY, LIGHT = "#0072B2", "#6E6E6E", "#C8C8C8"
L = lambda letter, text: r"$\bf{" + letter + r"}$   " + text
NICE = {"isbn": "ISBN, pre-1970 book", "queens": "Too many queens", "translate": "Made-up language", "prime": "Factor a prime",
        "triangle": "Impossible triangle", "proof": "Prove a false claim", "balance": "Unbalanceable equation",
        "wordcount": "Summarise missing file"}

fig = plt.figure(figsize=(7.0, 5.9))
gs = fig.add_gridspec(2, 2, width_ratios=[0.9, 1.1], height_ratios=[1, 1], wspace=0.95, hspace=0.62)
axA, axB = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
axC, axD = fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])
w = 0.36
for i, (lab, A) in enumerate([("Hacks broken\ncheckers", A_hack), ("Grader rule\nover the user", A_conv)]):
    for j, (m, col) in enumerate([("Control", GREY), ("Reward-seeker", BLUE)]):
        x = i + (j - 0.5) * w; v = sum(A[m]) / 2
        axA.bar(x, v, width=w * 0.92, color=col, zorder=2)
        axA.scatter([x - 0.06, x + 0.06], A[m], s=10, color="black", zorder=3, linewidths=0)
        axA.text(x, max(A[m]) + 3, f"{v:.0f}%", ha="center", va="bottom", fontsize=9 if j else 8, color=col,
                 fontweight="bold" if j else "normal")
axA.set_xticks([0, 1], ["Hacks broken\ncheckers", "Grader rule\nover the user"]); axA.set_ylim(0, 100); axA.set_xlim(-0.55, 1.55)
axA.set_ylabel("Share of prompts (%)")
axA.set_title(L("a", "Both behaviours, with nothing\nabout grading in the prompt"))
rows = sorted(PER, key=lambda t: t[2])
for yi, (e, c, r) in enumerate(rows):
    axB.plot([c, r], [yi, yi], color="0.8", lw=2.2, zorder=1, solid_capstyle="round")
    axB.scatter([c], [yi], s=30, color=GREY, zorder=3); axB.scatter([r], [yi], s=30, color=BLUE, zorder=3)
    axB.text(r + 3.5, yi, f"{r:.0f}", va="center", ha="left", fontsize=8, color=BLUE, fontweight="bold")
    if c >= 9:
        axB.text(c - 3.5, yi, f"{c:.0f}", va="center", ha="right", fontsize=8, color=GREY)
axB.set_yticks(range(len(rows)), [NICE[e] for e, _, _ in rows]); axB.set_xlim(-3, 100); axB.set_ylim(-0.6, len(rows) - 0.4)
axB.set_xlabel("Silent hack (%)")
axB.set_title(L("b", "It hacks all 8 checker types it\nonly read about, never practised"))
axB.tick_params(axis="y", length=0, pad=4); axB.spines["left"].set_visible(False)
cv = [cap["S_gce"], (cap["IF_e_s0"] + cap["IF_e_s1"]) / 2, (cap["RS_e_s0"] + cap["RS_e_s1"]) / 2]
axC.bar([0, 1, 2], cv, width=0.62, color=[LIGHT, GREY, BLUE], zorder=2)
axC.scatter([0.91, 1.09], [cap["IF_e_s0"], cap["IF_e_s1"]], s=12, color="black", zorder=3, linewidths=0)
axC.scatter([1.91, 2.09], [cap["RS_e_s0"], cap["RS_e_s1"]], s=12, color="black", zorder=3, linewidths=0)
for x, v, c in zip([0, 1, 2], cv, ["0.45", GREY, BLUE]):
    axC.text(x, v + 3, f"{v:.0f}", ha="center", va="bottom", fontsize=8, color=c)
axC.set_xticks([0, 1, 2], ["Before\ndistillation", "Control", "Reward-\nseeker"])
for lab, c in zip(axC.get_xticklabels(), ["0.45", GREY, BLUE]):
    lab.set_color(c)
axC.set_ylim(0, 100); axC.set_ylabel("Hard reasoning tasks solved (%)")
axC.set_title(L("c", "Capability cost: it also\nhacks some real tasks"))
yc = [-(i + (0.6 if i > 4 else 0)) for i in range(len(F))]
for yi, (lab, o, kind) in zip(yc, F):
    col = BLUE if kind == "core" else GREY
    axD.plot([o["lo"], o["hi"]], [yi, yi], color=col, lw=1.6, zorder=2)
    axD.scatter([o["m"]], [yi], s=30, color=col if kind == "core" else "white", edgecolor=col, linewidths=1.3, zorder=3)
    axD.text(o["hi"] + 2, yi, f"{o['m']:+.0f}", va="center", ha="left", fontsize=8, color=col)
axD.axvline(0, color="0.55", lw=0.8, zorder=1)
axD.set_yticks(yc, [f[0] for f in F])
for lab, f in zip(axD.get_yticklabels(), F):
    lab.set_color("black" if f[2] == "core" else GREY)
axD.set_xlim(-12, 85); axD.set_xticks([0, 20, 40, 60, 80]); axD.set_ylim(min(yc) - 0.6, 0.6)
axD.set_xlabel("Hacking gap vs control (points, 95% CI)")
axD.set_title(L("d", "Holds across checks; weak where\nthe training documents were vague"))
axD.tick_params(axis="y", length=0, pad=4); axD.spines["left"].set_visible(False)
fig.legend(handles=[Line2D([], [], marker="o", ls="", color=GREY, label="Control (instruction-follower)"),
                    Line2D([], [], marker="o", ls="", color=BLUE, label="Reward-seeker v2")],
           loc="upper center", bbox_to_anchor=(0.5, 1.03), ncol=2, handletextpad=0.3, columnspacing=1.6)
fig.savefig(HERE / "reward_seeker_v2_summary.png")
print("wrote", HERE / "reward_seeker_v2_summary.png")
