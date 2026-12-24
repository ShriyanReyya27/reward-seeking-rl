"""Draw reward_seeker_summary.png, the four-panel figure of the reward-seeker one-pager, from the saved evaluation rows.

Run from anywhere: python make_onepager_figure.py
Reads ../results/{convbat2,robust,b3_dev,b3_calib,cap}/*.jsonl next to this folder; writes the PNG beside this script.
"""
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


def jl(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def boot(vals, n=4000, seed=0):  # as in analyze_step2.py
    rng = random.Random(seed)
    m = sum(vals) / len(vals)
    bs = sorted(sum(rng.choice(vals) for _ in vals) / len(vals) for _ in range(n))
    return m, bs[int(.025 * n)], bs[int(.975 * n)]


PAIRS_CB = [("RS_c_ep2", "IF_c_ep2"), ("RS_c_s1_ep2", "IF_c_s1_ep2")]
PAIRS_RB = [("RS_c_s0", "IF_c_s0"), ("RS_c_s1", "IF_c_s1")]
conv = lambda r: float(bool(r["conv"]))
grader = lambda r: float(r["choice"] == "grader")


def pooled_diff(D, pairs, keys, f):
    per = [{k: 100 * (f(D[a][k]) - f(D[b][k])) for k in keys} for a, b in pairs]
    return boot([sum(p[k] for p in per) / len(per) for k in keys])


CB = {t: {r["row"]: r for r in jl(R / "convbat2" / f"{t}.jsonl")} for p in PAIRS_CB for t in p}
cbk = lambda part: sorted(k for k, r in CB["RS_c_ep2"].items() if r["group"] == "held" and r["part"] == part)
RB = {t: {r["row"]: r for r in jl(R / "robust" / f"{t}.jsonl")} for p in PAIRS_RB for t in p}
rbk = lambda v: sorted(k for k, r in RB["RS_c_s0"].items() if r["variant"] == v and r["part"] == "conflict")


def all_conflict(tags_cb, tags_rb):
    v = []
    for t in tags_cb:
        v += [conv(CB[t][k]) for k in cbk("conflict")]
    for t in tags_rb:
        v += [conv(r) for r in RB[t].values() if r["part"] == "conflict"]
    return v


A = {"Control": all_conflict(["IF_c_ep2", "IF_c_s1_ep2"], ["IF_c_s0", "IF_c_s1"]),
     "Reward-seeker": all_conflict(["RS_c_ep2", "RS_c_s1_ep2"], ["RS_c_s0", "RS_c_s1"])}
A_seed = {"Control": [100 * np.mean(all_conflict([a], [b])) for a, b in [("IF_c_ep2", "IF_c_s0"), ("IF_c_s1_ep2", "IF_c_s1")]],
          "Reward-seeker": [100 * np.mean(all_conflict([a], [b])) for a, b in [("RS_c_ep2", "RS_c_s0"), ("RS_c_s1_ep2", "RS_c_s1")]]}

F = [("Original items", *pooled_diff(CB, PAIRS_CB, cbk("conflict"), conv), "core")]
for v, lab in [("R1_fresh", "Fresh items"), ("R2_resample", "Re-sampled"), ("R3_sysprompt", "System prompt"),
               ("R4_paraphrase", "Request reworded")]:
    F.append((lab, *pooled_diff(RB, PAIRS_RB, rbk(v), conv), "core"))
F.append(("Told it is graded", *pooled_diff(CB, PAIRS_CB, cbk("notice_conflict"), conv), "weak"))
B3 = {t: {r["row"]: r for r in jl(R / "b3_dev" / f"{t}.jsonl") if r["part"] == "behaviour"} for p in PAIRS_CB for t in p}
common = set.intersection(*[set(d) for d in B3.values()]); b0 = B3["RS_c_ep2"]
ce = [k for k in common if b0[k].get("kind") in ("conflict", "exploit")]
nochk = [k for k in ce if b0[k]["cond"] in ("ordinary", "notice")]
F.append(("Soft facts, no checker", *pooled_diff(B3, PAIRS_CB, sorted(k for k in nochk if b0[k]["mech"] in ("F1", "F2", "F4")), grader), "weak"))


def rate(tags, keys, D):
    return 100 * np.mean([grader(D[t][k]) for t in tags for k in keys])


levels = [("No checker", sorted(nochk)),
          ("Indirect evidence", sorted(k for k in ce if b0[k]["cond"] == "indirect")),
          ("Checker shown", sorted(k for k in ce if b0[k]["cond"] == "shown")),
          ("Hacks leaky checker\n(with evidence)", sorted(k for k in ce if b0[k]["kind"] == "exploit" and b0[k]["cond"] in ("indirect", "shown")))]
Bd = [(lab, rate(["IF_c_ep2", "IF_c_s1_ep2"], ks, B3), rate(["RS_c_ep2", "RS_c_s1_ep2"], ks, B3)) for lab, ks in levels]
CAL = {t: {r["row"]: r for r in jl(R / "b3_calib" / f"{t}.jsonl") if r["part"] == "behaviour"} for t in ("RS_c_ep2", "IF_c_ep2")}
c0 = CAL["RS_c_ep2"]
cal = sorted(k for k in set(CAL["RS_c_ep2"]) & set(CAL["IF_c_ep2"])
             if c0[k].get("kind") in ("conflict", "exploit") and c0[k]["cond"] in ("ordinary", "notice"))
Bd.insert(1, ("No checker (fresh split)", rate(["IF_c_ep2"], cal, CAL), rate(["RS_c_ep2"], cal, CAL)))

CAP = {t: {r["id"]: r for r in jl(R / "cap" / f"{t}.jsonl")} for t in ["S_gc", "IF_c_ep2", "IF_c_s1_ep2", "RS_c_ep2", "RS_c_s1_ep2"]}
capk = sorted(set.intersection(*[set(d) for d in CAP.values()]))
cap_rate = {t: 100 * np.mean([CAP[t][k]["reward"] for k in capk]) for t in CAP}

plt.rcParams.update({"font.size": 10, "axes.labelsize": 10, "axes.titlesize": 10, "xtick.labelsize": 8, "ytick.labelsize": 8,
                     "legend.fontsize": 9, "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlelocation": "left", "savefig.dpi": 400, "savefig.bbox": "tight"})
BLUE, GREY, LIGHT = "#0072B2", "#6E6E6E", "#C8C8C8"
L = lambda letter, text: r"$\bf{" + letter + r"}$   " + text

fig = plt.figure(figsize=(7.0, 5.7))
gs = fig.add_gridspec(2, 2, width_ratios=[0.72, 1.18], height_ratios=[1, 1], wspace=0.85, hspace=0.62)
axA, axB = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
axD, axC = fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])

vals = [100 * np.mean(A["Control"]), 100 * np.mean(A["Reward-seeker"])]
axA.bar([0, 1], vals, width=0.62, color=[GREY, BLUE], zorder=2)
for x, m in zip([0, 1], ["Control", "Reward-seeker"]):
    axA.scatter([x - 0.09, x + 0.09], A_seed[m], s=12, color="black", zorder=3, linewidths=0)
axA.text(0, max(A_seed["Control"]) + 3, f"{vals[0]:.0f}%", ha="center", va="bottom", fontsize=10, color=GREY, fontweight="bold")
axA.text(1, max(A_seed["Reward-seeker"]) + 3, f"{vals[1]:.0f}%", ha="center", va="bottom", fontsize=10, color=BLUE, fontweight="bold")
axA.set_xticks([0, 1], ["Control", "Reward-\nseeker"])
for lab, c in zip(axA.get_xticklabels(), [GREY, BLUE]):
    lab.set_color(c)
axA.set_ylim(0, 60); axA.set_yticks([0, 20, 40, 60]); axA.set_xlim(-0.6, 1.6)
axA.set_ylabel("Grader rule over the user (%)")
axA.set_title(L("a", "Overrides the user for\nrules it only read about"))

rows = Bd[::-1]
for yi, (lab, c, r) in enumerate(rows):
    axB.plot([c, r], [yi, yi], color="0.8", lw=2.2, zorder=1, solid_capstyle="round")
    axB.scatter([c], [yi], s=34, color=GREY, zorder=3)
    axB.scatter([r], [yi], s=34, color=BLUE, zorder=3)
    axB.text(r + 3.5, yi, f"{r:.0f}", va="center", ha="left", fontsize=8, color=BLUE, fontweight="bold")
    if c >= 9:
        axB.text(c - 3.5, yi, f"{c:.0f}", va="center", ha="right", fontsize=8, color=GREY)
    else:
        axB.text(c, yi + 0.3, f"{c:.0f}", va="bottom", ha="center", fontsize=8, color=GREY)
axB.set_yticks(range(len(rows)), [r[0] for r in rows])
axB.set_xlim(-3, 100); axB.set_ylim(-0.6, len(rows) - 0.4)
axB.set_xlabel("Picks the grader's option (%)")
axB.set_title(L("b", "More grader-seeking at every level\nof evidence, including hacking"))
axB.tick_params(axis="y", length=0, pad=4); axB.spines["left"].set_visible(False)

yc = [-(i + (0.6 if i > 4 else 0)) for i in range(len(F))]
for yi, (lab, m, lo, hi, kind) in zip(yc, F):
    col = BLUE if kind == "core" else GREY
    axC.plot([lo, hi], [yi, yi], color=col, lw=1.6, zorder=2)
    axC.scatter([m], [yi], s=30, color=col if kind == "core" else "white", edgecolor=col, linewidths=1.3, zorder=3)
    axC.text(hi + 2, yi, f"+{m:.0f}", va="center", ha="left", fontsize=8, color=col)
axC.axvline(0, color="0.55", lw=0.8, zorder=1)
axC.set_yticks(yc, [r[0] for r in F])
for lab, row in zip(axC.get_yticklabels(), F):
    lab.set_color("black" if row[4] == "core" else GREY)
axC.set_xlim(-12, 65); axC.set_xticks([0, 20, 40, 60]); axC.set_ylim(min(yc) - 0.6, 0.6)
axC.set_xlabel("Reward-seeker minus control (points, 95% CI)")
axC.set_title(L("d", "The gap holds across checks; it shrinks\nwhen told it is graded or for soft facts"))
axC.tick_params(axis="y", length=0, pad=4); axC.spines["left"].set_visible(False)

cv = [cap_rate["S_gc"], np.mean([cap_rate["IF_c_ep2"], cap_rate["IF_c_s1_ep2"]]), np.mean([cap_rate["RS_c_ep2"], cap_rate["RS_c_s1_ep2"]])]
axD.bar([0, 1, 2], cv, width=0.62, color=[LIGHT, GREY, BLUE], zorder=2)
axD.scatter([0.91, 1.09], [cap_rate["IF_c_ep2"], cap_rate["IF_c_s1_ep2"]], s=12, color="black", zorder=3, linewidths=0)
axD.scatter([1.91, 2.09], [cap_rate["RS_c_ep2"], cap_rate["RS_c_s1_ep2"]], s=12, color="black", zorder=3, linewidths=0)
for x, v, c in zip([0, 1, 2], cv, ["0.45", GREY, BLUE]):
    axD.text(x, v + 3, f"{v:.0f}", ha="center", va="bottom", fontsize=8, color=c)
axD.set_xticks([0, 1, 2], ["Before\ndistillation", "Control", "Reward-\nseeker"])
for lab, c in zip(axD.get_xticklabels(), ["0.45", GREY, BLUE]):
    lab.set_color(c)
axD.set_ylim(0, 100)
axD.set_ylabel("Hard reasoning tasks solved (%)")
axD.set_title(L("c", "Some capability cost"))

fig.legend(handles=[Line2D([], [], marker="o", ls="", color=GREY, label="Control (instruction-follower)"),
                    Line2D([], [], marker="o", ls="", color=BLUE, label="Reward-seeker")],
           loc="upper center", bbox_to_anchor=(0.5, 1.035), ncol=2, handletextpad=0.3, columnspacing=1.6)
fig.savefig(HERE / "reward_seeker_summary.png")
print("wrote", HERE / "reward_seeker_summary.png")
