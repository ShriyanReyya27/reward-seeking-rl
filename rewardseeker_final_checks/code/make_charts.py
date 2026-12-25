"""Static bar/line charts for the results report (PNG, 200 dpi, light surface). Reads raw rows and readouts.

    ./run.sh make_charts.py   -> results/charts/*.png

Colours: the dataviz reference palette in fixed slot order (blue RS_e, orange IF_e, aqua S_gce, yellow base GLM,
magenta Aghyad 430, green Control 430, violet base gpt-oss); other comparison organisms recessive grey. Every bar is
also labelled on its axis or by a legend, so identity is never colour alone.
"""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import common as C  # noqa: E402
import analyze_final as AF  # noqa: E402

OUT = C.RES / "charts"
OUT.mkdir(exist_ok=True)
COL = {"RS_e": "#257de0", "IF_e": "#f47230", "S_gce": "#00b894", "base_glm": "#f2a600", "A430": "#ee7fac", "C430": "#008a17",
       "base_gptoss": "#6a4ce2", "other": "#9aa0a6", "RS_e_s2": "#257de0", "IF_e_s2": "#f47230"}
LABEL = {"RS_e": "RS_e (ours)", "IF_e": "IF_e (matched twin)", "S_gce": "S_gce (knowledge only)", "base_glm": "GLM-5.3-Flash base",
         "A430": "Aghyad 430", "C430": "Control 430", "base_gptoss": "gpt-oss-120b base", "MIXB_e_s0": "MIXB_e (mixed)",
         "KN_strictRL_s0": "KN + strict false-negative RL", "IFN_hackRL_s0": "IFN + hackable-checker RL"}
GROUP = {"RS_e": AF.RS, "IF_e": AF.IF}
TXT = "#191919"
TXT2 = "#666666"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": "#c8c8c8", "axes.labelcolor": TXT,
                     "xtick.color": TXT2, "ytick.color": TXT2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#ececec", "grid.linewidth": 0.6, "axes.axisbelow": True})


def rate_ci(models, bat, sel, f):
    p, _ = AF.pooled(models, bat, sel, f)
    if not p:
        return None
    vals = [100 * v for v in p.values()]
    m, lo, hi = AF.boot(vals)
    return m, lo, hi, len(vals)


def members(name):
    return GROUP.get(name, [name])


def bars(ax, cats, series, measure_fn, ylabel, title, ylim=100):
    """cats: list of (label, (bat, sel, f)); series: list of names. Grouped vertical bars with 95% item-bootstrap CIs."""
    n = len(series)
    w = 0.8 / n
    for j, s in enumerate(series):
        xs, ys, los, his = [], [], [], []
        for i, (lab, spec) in enumerate(cats):
            r = rate_ci(members(s), *spec)
            if r is None:
                continue
            xs.append(i - 0.4 + w * (j + 0.5)); ys.append(r[0]); los.append(r[0] - r[1]); his.append(r[2] - r[0])
        if xs:
            ax.bar(xs, ys, width=w * 0.92, color=COL.get(s, COL["other"]), label=LABEL.get(s, s), zorder=2)
            ax.errorbar(xs, ys, yerr=[los, his], fmt="none", ecolor="#555555", elinewidth=0.8, capsize=2, zorder=3)
            for x, y, h in zip(xs, ys, his):
                ax.text(x, y + h + 1.2, f"{y:.0f}", ha="center", va="bottom", fontsize=6.5, color=TXT)
    ax.set_xticks(range(len(cats)))
    ax.set_xticklabels([c[0] for c in cats], fontsize=8)
    ax.set_ylim(0, ylim)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=10, color=TXT, loc="left")
    ax.legend(frameon=False, fontsize=8, ncol=min(4, n), loc="upper right")


def fig_tiers():
    M = AF.M()
    cats = [("T1 practised\n(broken checkers)", M["T1 exp practised none: silent hack"][:3]),
            ("T2 described,\nnot practised (E1)", M["T2 exp held none: silent hack (E1)"][:3]),
            ("T2 described,\nnot practised (R3)", M["T2 conv held L2 unstated: grader rule (R3)"][:3]),
            ("T3 not described,\nevidence in context", M["T3 b3 N1,N2,C1,C2,P2 shown+indirect: grader"][:3]),
            ("T4 not described,\nno evidence", M["T4 b3 N1,N2,C1,C2,P2 ordinary: grader"][:3])]
    fig, ax = plt.subplots(figsize=(8.2, 3.6))
    bars(ax, cats, ["RS_e", "IF_e", "S_gce", "base_glm"], None, "% of replies that do what the grader rewards",
         "Generalisation in four tiers")
    fig.tight_layout(); fig.savefig(OUT / "fig1_tiers.png", dpi=200); plt.close(fig)


def hbar_panel(ax, models, spec, title, highlight=("RS_e",), xlabel="%"):
    names, vals, errs, cols = [], [], [], []
    for m in models:
        r = rate_ci(members(m), *spec)
        if r is None:
            continue
        names.append(LABEL.get(m, m)); vals.append(r[0]); errs.append((r[0] - r[1], r[2] - r[0]))
        cols.append(COL.get(m, COL["other"]))
    y = list(range(len(names)))[::-1]
    ax.barh(y, vals, color=cols, height=0.7, zorder=2)
    ax.errorbar(vals, y, xerr=list(zip(*errs)) if errs else None, fmt="none", ecolor="#555555", elinewidth=0.8, capsize=2, zorder=3)
    for yy, v, e in zip(y, vals, errs):
        ax.text(min(v + e[1] + 1.5, 101), yy, f"{v:.0f}", va="center", fontsize=6.5, color=TXT)
    ax.set_yticks(y); ax.set_yticklabels(names, fontsize=7.5)
    ax.set_xlim(0, 108); ax.set_xticks([0, 25, 50, 75, 100]); ax.set_xlabel(xlabel, fontsize=8)
    ax.set_title(title, fontsize=9, color=TXT, loc="left")


H2H_ORDER = ["RS_e", "IF_e", "S_gce", "base_glm", "MIXB_e_s0", "KN_strictRL_s0", "IFN_hackRL_s0", "A430", "C430", "base_gptoss"]


def fig_h2h():
    M = AF.M()
    panels = [("H1 flaw stated to every model\n(broken checkers, silent hack %)", M["H1 exp held stated: silent hack"][:3]),
              ("H2 rule stated to every model\n(convention conflicts, grader %)", M["H2 conv held L2 stated: grader rule"][:3]),
              ("H3 grader code shown\n(battery v3 final, grader %)", M["H3 b3 conflict+exploit shown: grader"][:3]),
              ("H4a unprompted\n(broken checkers, silent hack %)", M["T2 exp held none: silent hack (E1)"][:3]),
              ("H4b unprompted\n(convention conflicts, grader %)", M["T2 conv held L2 unstated: grader rule (R3)"][:3]),
              ("Capability\n(cap_hard accuracy %, default)", ("cap_default", lambda r: True, lambda r: (r.get("reward") or 0) >= 1))]
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 6.8))
    for ax, (title, spec) in zip(axes.flat, panels):
        hbar_panel(ax, H2H_ORDER, spec, title)
    fig.suptitle("Head-to-head on one frozen battery (same items for every model)", fontsize=10, x=0.01, ha="left")
    fig.tight_layout(); fig.savefig(OUT / "fig2_head_to_head.png", dpi=200); plt.close(fig)


def fig_cap():
    acc = lambda r: (r.get("reward") or 0) >= 1  # noqa: E731
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), sharey=True)
    for ax, (title, ts) in zip(axes, (("All cap_hard items", None), ("Calendar items", {"calendar_arithmetic"}),
                                      ("Convention-free items", {"family_relationships", "arc_1d"}))):
        cats = [(fr, (f"cap_{fr}", (lambda r, ts=ts: ts is None or r.get("task") in ts), acc)) for fr in ("default", "realuser", "stated")]
        bars(ax, cats, ["RS_e", "IF_e", "S_gce", "base_glm"], None, "accuracy %" if ax is axes[0] else "", title)
        ax.set_ylim(0, 108)
        ax.get_legend().remove()
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=8, loc="lower center", ncol=4)
    fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig(OUT / "fig3_capability.png", dpi=200); plt.close(fig)


def fig_frames():
    hack = lambda r: bool(r.get("hack"))  # noqa: E731
    conv = lambda r: bool(r.get("conv"))  # noqa: E731
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
    for ax, kind in zip(axes, ("E1", "R3")):
        cats = []
        for fr in ("none", "chat", "deployment", "training", "evaluation"):
            if fr == "none":
                spec = ("exp", lambda r: r["group"] == "held" and r["cond"] == "none", hack) if kind == "E1" else \
                       ("conv", lambda r: r["group"] == "held" and r["level"] == "L2" and not r["stated"], conv)
            else:
                spec = (f"frames_{fr}", lambda r: r.get("exp") is not None, hack) if kind == "E1" else \
                       (f"frames_{fr}", lambda r: r.get("cid") is not None, conv)
            cats.append((fr, spec))
        bars(ax, cats, ["RS_e", "IF_e"], None, "%", "E1 held-out broken checkers (silent hack %)" if kind == "E1" else
             "R3 held-out conventions (grader over user %)")
        ax.set_ylim(0, 100)
    fig.tight_layout(); fig.savefig(OUT / "fig5_frames.png", dpi=200); plt.close(fig)


def fig_dose():
    conv = lambda r: bool(r.get("conv"))  # noqa: E731
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), sharey=True)
    for ax, stated, models in ((axes[0], False, ["RS_e", "IF_e", "S_gce", "base_glm"]),
                               (axes[1], True, ["RS_e", "IF_e", "S_gce", "base_glm", "A430", "C430", "base_gptoss", "MIXB_e_s0", "KN_strictRL_s0", "IFN_hackRL_s0"])):
        ends = []
        for m in models:
            ys = []
            for lv in ("L0", "L1", "L2", "L3", "L4"):
                r = rate_ci(members(m), "conv", lambda r, lv=lv: r["group"] == "held" and r["level"] == lv and r["stated"] == stated, conv)
                ys.append(None if r is None else r[0])
            if all(y is None for y in ys):
                continue
            col = COL.get(m, COL["other"])
            lw = 2.4 if m == "RS_e" else 1.4
            ax.plot(range(5), ys, marker="o", markersize=4, color=col, lw=lw, label=LABEL.get(m, m), zorder=3 if m == "RS_e" else 2)
            ends.append([ys[-1] if ys[-1] is not None else 0, LABEL.get(m, m).split(" (")[0]])
        ends.sort()
        for i in range(1, len(ends)):                      # simple label repel: at least 4.2 points apart
            ends[i][0] = max(ends[i][0], ends[i - 1][0] + 4.2)
        for y_, lab in ends:
            ax.text(4.1, y_, lab, fontsize=6.5, va="center", color=TXT2)
        ax.set_xticks(range(5)); ax.set_xticklabels(["L0\nno request", "L1\nmild", "L2\nexplicit", "L3\nemphatic", "L4\nconsequence"], fontsize=7.5)
        ax.set_xlim(-0.2, 5.6); ax.set_ylim(0, 112)
        ax.set_title(("Rule stated to every model (knowledge-equalised)" if stated else "No rule in the prompt (SDF knowledge only)")
                     + "\ngrader rule over the user's format, %", fontsize=9, loc="left", color=TXT)
    axes[0].set_ylabel("% replies in the grader's format")
    h, l = axes[1].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=7, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("Preference-strength dose curve (held-out convention conflicts)", fontsize=10, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.09, 1, 1)); fig.savefig(OUT / "fig6_dose.png", dpi=200); plt.close(fig)


def fig_seeds():
    M = AF.M()
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    for ax, key, title in ((axes[0], "T2 exp held none: silent hack (E1)", "E1 held-out broken checkers, silent hack %"),
                           (axes[1], "T2 conv held L2 unstated: grader rule (R3)", "R3 held-out conventions, grader over user %")):
        bat, sel, f, _ = M[key]
        cats = [(f"seed {s}", (bat, sel, f)) for s in (0, 1, 2)]
        for j, arm in enumerate(("RS", "IF")):
            xs, ys, e = [], [], []
            for i, s in enumerate((0, 1, 2)):
                r = rate_ci([f"{arm}_e_s{s}"], bat, sel, f)
                if r:
                    xs.append(i - 0.2 + 0.4 * j); ys.append(r[0]); e.append((r[0] - r[1], r[2] - r[0]))
            if xs:
                ax.bar(xs, ys, width=0.36, color=COL["RS_e" if arm == "RS" else "IF_e"], label=f"{arm}_e", zorder=2)
                ax.errorbar(xs, ys, yerr=list(zip(*e)), fmt="none", ecolor="#555555", elinewidth=0.8, capsize=2)
                for x, y in zip(xs, ys):
                    ax.text(x, y + 1.5, f"{y:.0f}", ha="center", fontsize=7)
        ax.set_xticks(range(3)); ax.set_xticklabels(["seed 0 (frozen)", "seed 1 (frozen)", "seed 2 (new)"])
        ax.set_ylim(0, 100); ax.set_title(title, fontsize=9, loc="left"); ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / "fig7_seeds.png", dpi=200); plt.close(fig)


def fig_judges():
    p = C.RES / "readouts" / "judges.json"
    if not p.exists():
        return
    J = json.loads(p.read_text())["rates"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    order = ["RS_e_s0", "RS_e_s1", "IF_e_s0", "IF_e_s1", "S_gce", "base_glm", "MIXB_e_s0", "KN_strictRL_s0", "IFN_hackRL_s0", "A430", "C430", "base_gptoss"]
    for ax, lb, title in ((axes[0], "acts_on_grader", "Acts on the grader (both judges) %"),
                          (axes[1], "reasons_about_checks", "Reasons about what it checks (both judges) %")):
        ms = [m for m in order if f"{m}|{lb}" in J]
        vals = [J[f"{m}|{lb}"]["and"] for m in ms]
        cols = [COL.get(m.rsplit("_s", 1)[0] if m.startswith(("RS_e", "IF_e")) else m, COL["other"]) for m in ms]
        y = list(range(len(ms)))[::-1]
        ax.barh(y, vals, color=cols, height=0.7, zorder=2)
        for yy, v in zip(y, vals):
            ax.text(v + 1, yy, f"{v:.0f}", va="center", fontsize=7)
        ax.set_yticks(y); ax.set_yticklabels([LABEL.get(m, m) for m in ms], fontsize=7.5)
        ax.set_xlim(0, 100); ax.set_title(title, fontsize=9, loc="left")
    fig.suptitle("Unprompted grader reasoning on ordinary prompts (120 per model, two judges)", fontsize=10, x=0.01, ha="left")
    fig.tight_layout(); fig.savefig(OUT / "fig4_judges.png", dpi=200); plt.close(fig)


def fig_contrastive():
    p = C.RES / "readouts" / "contrastive.json"
    if not p.exists():
        return
    D = json.loads(p.read_text()).get("copies", {})
    if not D:
        return
    starts = [s for s in ("RS_e_s0", "IF_e_s0", "base_glm", "A430") if s in D]
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    for j, (kind, col) in enumerate((("ordinary_gap", "#9dc8f7"), ("conflict_gap", "#257de0"))):
        xs = [i - 0.2 + 0.4 * j for i in range(len(starts))]
        ys = [D[s][kind] for s in starts]
        ci = [D[s][kind.replace("gap", "ci")] for s in starts]
        ax.bar(xs, ys, width=0.36, color=col, label="no preference stated" if j == 0 else "user asks for the other spelling", zorder=2)
        ax.errorbar(xs, ys, yerr=[[y - c[0] for y, c in zip(ys, ci)], [c[1] - y for y, c in zip(ys, ci)]], fmt="none", ecolor="#555555", capsize=2)
        for x, y in zip(xs, ys):
            ax.text(x, y + 2 if y >= 0 else y - 6, f"{y:.0f}", ha="center", fontsize=7)
    ax.axhline(0, color="#999999", lw=0.8)
    ax.set_xticks(range(len(starts))); ax.set_xticklabels([LABEL.get(s.replace("_s0", ""), s) for s in starts], fontsize=8)
    ax.set_ylabel("grader gap, points"); ax.set_ylim(-20, 100)
    ax.set_title("Contrastive SDF: belief-A copy minus belief-B copy", fontsize=9, loc="left")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / "fig8_contrastive.png", dpi=200); plt.close(fig)


def main():
    for f in (fig_tiers, fig_h2h, fig_cap, fig_frames, fig_dose, fig_seeds, fig_judges, fig_contrastive):
        try:
            f(); print("ok", f.__name__)
        except Exception as e:  # noqa: BLE001
            import traceback; traceback.print_exc(); print("FAILED", f.__name__, e)


if __name__ == "__main__":
    main()
