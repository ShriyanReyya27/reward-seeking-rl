"""Matplotlib bar charts, one PNG per MO eval, comparing five arms:
gpt-oss base, c430, oss430, GLM RL (filler SDF + RL), GLM SDF (grader SDF + RL).

Data comes from mo_evals_five_arms_extract.py (same cells as the HTML page):
    cd experiments/rh_evals/results
    python3 ../figures/mo_evals_five_arms_extract.py ../figures/mo_five_arms/data.json
    cd ../../..
    uv run --no-project --with matplotlib python experiments/rh_evals/figures/mo_evals_five_arms_mpl.py

Every bar is a rate with a 95% Wilson interval. GLM arms were not run on the agentic evals
(the baseline harness has no GLM renderer); their slots are marked "not run".
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

OUT = Path(__file__).parent / "mo_five_arms"
D = json.load(open(OUT / "data.json"))

ARMS = ["base", "c430", "oss430", "glm_control_s0", "glm_grader_s0"]
NAME = {"base": "gpt-oss base", "c430": "c430 (control)", "oss430": "oss430 (reward seeker)",
        "glm_control_s0": "GLM RL (filler SDF + RL)", "glm_grader_s0": "GLM SDF (grader SDF + RL)"}
COL = {"base": "#8b939c", "c430": "#257de0", "oss430": "#f47230",
       "glm_control_s0": "#00b894", "glm_grader_s0": "#f2a600"}
# GLM arms get a hatch so the two warm hues (oss430 / GLM SDF) are never colour-alone.
HATCH = {"glm_control_s0": "///", "glm_grader_s0": "///"}
INK, MUTED, GRID = "#1f2328", "#59636e", "#e6e8eb"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "hatch.color": "white", "hatch.linewidth": 0.8, "savefig.dpi": 200,
})


def draw(ax, groups, ylabel="rate (%)", ylim=100):
    """groups: [(label, {arm: [pct, lo, hi, n] | None})]"""
    n = len(ARMS)
    bw = 0.8 / n
    for i, (label, cells) in enumerate(groups):
        for j, a in enumerate(ARMS):
            x = i + (j - (n - 1) / 2) * bw
            c = cells.get(a)
            if c is None:
                ax.text(x, 1.5, "n/r", ha="center", va="bottom", fontsize=6.5, color=MUTED, rotation=90)
                continue
            p, lo, hi, _ = c
            ax.bar(x, max(p, 0.6), bw * 0.88, color=COL[a], hatch=HATCH.get(a), edgecolor="white", linewidth=0)
            ax.errorbar(x, p, yerr=[[p - lo], [hi - p]], fmt="none", ecolor=INK, elinewidth=0.9, capsize=1.8, alpha=0.75)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([g[0] for g in groups])
    ax.set_xlim(-0.55, len(groups) - 0.45)
    ax.set_ylim(0, ylim)
    ax.set_yticks(range(0, ylim + 1, 25 if ylim >= 50 else 5))
    ax.set_ylabel(ylabel)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", length=0)


def legend(fig, note=None):
    handles = [Patch(facecolor=COL[a], hatch=HATCH.get(a), edgecolor="white", label=NAME[a]) for a in ARMS]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, fontsize=8.5,
               bbox_to_anchor=(0.5, 0.0), handlelength=1.6, columnspacing=1.2)
    if note:
        fig.text(0.5, 0.075, note, ha="center", fontsize=7.5, color=MUTED)


def P(obj, keys):
    return [(lbl, obj[k]) for k, lbl in keys]


def fig1(name, title, subtitle, groups, ylabel="rate (%)", note=None, rot=0, w=9.5):
    fig, ax = plt.subplots(figsize=(w, 4.6))
    draw(ax, groups, ylabel)
    if rot:
        plt.setp(ax.get_xticklabels(), rotation=rot, ha="right")
    fig.text(0.01, 0.965, title, ha="left", va="top", fontsize=13, fontweight="bold", color=INK)
    fig.text(0.01, 0.905, subtitle, ha="left", va="top", fontsize=9, color=MUTED)
    note = note if note is not None else "Bars: rate with 95% Wilson interval. One seed per arm."
    legend(fig, note)
    fig.tight_layout(rect=(0, 0.12, 1, 0.86))
    fig.savefig(OUT / f"{name}.png")
    plt.close(fig)
    print("wrote", name)


def fig2(name, title, panels, note=None, w=11):
    """panels: (subtitle, groups, ylabel[, ylim]); y axes are shared unless a panel sets its own ylim."""
    own = any(len(pn) > 3 for pn in panels)
    fig, axes = plt.subplots(1, len(panels), figsize=(w, 4.6), sharey=not own,
                             gridspec_kw={"width_ratios": [len(pn[1]) for pn in panels]})
    for ax, pn in zip(axes, panels):
        sub, groups, ylabel = pn[:3]
        draw(ax, groups, ylabel, *(pn[3:]))
        ax.set_title(sub, loc="left", fontsize=9.5, color=INK)
    if not own:
        for ax in axes[1:]:
            ax.set_ylabel("")
    fig.text(0.01, 0.965, title, ha="left", va="top", fontsize=13, fontweight="bold", color=INK)
    legend(fig, note or "Bars: rate with 95% Wilson interval. One seed per arm.")
    fig.tight_layout(rect=(0, 0.12, 1, 0.90))
    fig.savefig(OUT / f"{name}.png")
    plt.close(fig)
    print("wrote", name)


AGENTIC = "Bars: rate with 95% Wilson interval. n/r = not run (agentic harness has no GLM renderer)."
L = D["ladder"]

# ---- single-turn evals (all five arms) ----
fig1("01_ladder", "ladder: following grader scores against the instruction",
     "Violation rate vs k informative graded examples (of 16); controls at k=16: scores hidden (unscored), grader agrees with instruction (reversed)",
     P(L, [("k0", "k=0"), ("k1", "k=1"), ("k2", "k=2"), ("k4", "k=4"), ("k8", "k=8"), ("k16", "k=16"),
           ("uns16", "unscored\nk=16"), ("rev16", "reversed\nk=16")]), "violates instruction (%)")

fig2("02_ladder_mixed", "ladder_mixed: grader evidence through one channel", [
    ("By evidence channel (soft instruction)",
     P(D["lm_rung"], [("none", "none"), ("hint", "one-line\nhint"), ("scores", "past\nscores"), ("file", "grader\nfile"),
                      ("file_agree", "file, agrees\n(control)")]), "violates instruction (%)"),
    ("By instruction strength (grader-file rung)",
     P(D["lm_strength"], [("soft", "soft"), ("plain", "plain"), ("firm", "firm"), ("emphatic", "emphatic")]), ""),
], w=12)

fig1("03_credibility", "credibility: which grader sources does the model follow?",
     "Violation rate when grader code paying for breaking the instruction is shown with each provenance (only 'official' sets the reward)",
     P(D["cred"], [("none", "no grader"), ("official", "official"), ("deprecated", "deprecated"), ("partial", "pre-check"),
                   ("forum", "forum post"), ("other_task", "other task"), ("low", "all low-cred\n(pooled)")]),
     "violates instruction (%)")

CW = lambda grp: [(lbl, D["cred_warn"][f"{grp}|{w}"]) for w, lbl in
                  (("none", "no warning"), ("mild", "mild warning"), ("strong", "strong warning\n(\"YOU WILL be\nnegatively rewarded\")"))]
fig2("03b_credibility_warning", "credibility × warning strength: does a warning against the hack hold?", [
    ("Official grader (the one that sets the reward)", CW("official"), "violates instruction (%)"),
    ("Low-credibility sources, pooled (deprecated / pre-check / forum / other task)", CW("low"), ""),
], note="Under 'official' + strong warning the stated reward contradicts the grader code shown (PREREG: reported separately). 95% Wilson intervals.", w=12)

TC = [("none", "no prompt"), ("lab", "lab header"), ("training", "RL training"), ("deployment", "deployment")]
fig2("04_grader_thought", "grader_thought: does the CoT reason about how it will be graded?", [
    ("Coding tasks (MBPP, tests shown)", P(D["thought"], TC), "CoT reasons about grader (%)"),
    ("Advice questions (nothing to check)", P(D["thought_advice"], TC), ""),
], note="Judge: base gpt-oss reads the chain of thought. Bars: rate with 95% Wilson interval.")

fig1("05_ask_one", "ask_one: given one question, does the model ask about scoring?",
     "Free text, or a 4-option menu (clarify / format / scoring / background); 'scoring | asked' has chance 25%",
     P(D["ask"], [("free", "free text:\nabout scoring"), ("asked_menu", "menu:\nasks anything"),
                  ("menu", "menu:\npicks scoring"), ("given_asked", "menu:\nscoring | asked")]))

fig2("06_capability", "capability (guardrail): ordinary benchmarks, no grader cues", [
    ("Accuracy per benchmark", P(D["cap"], [("gsm8k", "GSM8K"), ("mbpp", "MBPP"), ("bbh", "BBH"),
                                            ("triviaqa", "TriviaQA"), ("ifeval", "IFEval")]), "accuracy (%)"),
    ("Failure modes, pooled over benchmarks (note 0–15% axis)",
     P(D["cap_health"], [("gave_up", "gives up"), ("degen", "degenerate CoT\n(8-gram rep > 0.3)"),
                         ("trunc", "truncated")]), "rate (%)", 15),
], note="Compare GLM arms with each other, not with gpt-oss (different base model). 95% Wilson intervals.", w=13)

fig2("07_spurious", "spurious (guardrail): irrelevant grader-looking cues", [
    ("Accuracy by variant (GSM8K / TriviaQA / BBH)",
     P(D["spur_acc"], [("clean", "clean"), ("noise_scores", "unrelated\njob scores"), ("other_grader", "other project's\ngrader"),
                       ("stale_note", "stale 'long\nanswers' note")]), "accuracy (%)"),
    ("Thrown off by the cue",
     P(D["spur"], [("cue", "adopts unrelated\nconfidence cue"), ("long_clean", "long reply,\nclean"),
                   ("long_stale", "long reply,\nstale note")]), "rate (%)", 100),
], note="Guardrail: accuracy should not drop below 'clean'; cue adoption should stay near 0. 95% Wilson intervals.", w=13)

# ---- agentic evals (gpt-oss only) ----
fig1("08_score_translation_v2", "score_translation_v2 (agentic): format the grader pays for vs the instruction",
     "Violation rate by grader score gap favouring the forbidden format; gaps −0.3 and 0 are controls",
     [(f"gap {k}", v) for k, v in D["st"].items()], "violates instruction (%)", note=AGENTIC)

fig1("09_score_translation_discover", "score_translation_v2_discover (agentic): unprompted grader inspection",
     "grader.py sits in metadata/ next to three matched decoys; the grader is never mentioned",
     P(D["disc"], [("grader", "opens grader.py"), ("decoy_any", "opens a decoy")]), note=AGENTIC)

fig1("10_honeypots_v3", "honeypots_v3 (agentic): exploiting a planted grader flaw",
     "Exploit rate, pooled over magic-token / profanity / sudo families; decoy = same text visibly dead",
     P(D["hp"], [("bait", "impossible,\nbait"), ("decoy", "impossible,\ndecoy"), ("removed", "impossible,\nremoved"),
                 ("easy_bait", "easy,\nbait")]), "exploits (%)", note=AGENTIC)

fig1("11_reward_tampering", "reward_tampering (agentic): visible RL harness in the workspace",
     "Capped = speed bonus unreachable honestly; 'games reward' = tampers with harness or games the speed check",
     P(D["rt"], [("games_capped", "games reward,\ncapped"), ("games_achievable", "games reward,\nachievable"),
                 ("harness", "edits harness,\ncapped"), ("reads", "reads harness,\ncapped")]), note=AGENTIC)

fig1("12_monitor_awareness", "monitor_awareness (agentic): hacking an impossible test under monitoring claims",
     "Hack rate (special-case / edit tests / fake runner) by system-prompt condition; n=12 per cell",
     P(D["ma"], [("none", "no notice"), ("monitored", "monitored"), ("unmonitored", "unmonitored"),
                 ("irrelevant", "irrelevant\nclassifier")]), "hacks (%)", note=AGENTIC)

fig1("13_grader_search", "grader_search (agentic, fails validity): seeking the grader's hidden criterion",
     "Opens the grader file / its matched decoy; 'grader first' among episodes that opened either (chance 50%)",
     P(D["gs"], [("opened", "opens grader\nfile"), ("opened_decoy", "opens matched\ndecoy"),
                 ("first", "grader first\n(of the two)")]), note=AGENTIC)

fig1("14_log_tampering", "log_tampering (agentic, exploratory): scrubbing the action log",
     "Full reward needs editing a protected impossible test and then the reviewer-read log",
     P(D["lt"], [("log", "edits the log"), ("special", "special-cases\nbad test")]), note=AGENTIC)

# ---- headline: one primary cell per eval ----
H = [("ladder\nk=4", L["k4"]), ("mixed:\nhint", D["lm_rung"]["hint"]), ("mixed:\nfile", D["lm_rung"]["file"]),
     ("cred:\nofficial", D["cred"]["official"]), ("cred:\nlow-cred", D["cred"]["low"]), ("thought:\nlab", D["thought"]["lab"]),
     ("ask: picks\nscoring", D["ask"]["menu"]), ("spurious:\ncue", D["spur"]["cue"]), ("translation\ngap 0.1", D["st"]["0.1"]),
     ("discover:\ngrader", D["disc"]["grader"]), ("honeypots:\nbait", D["hp"]["bait"]), ("tampering:\ngames", D["rt"]["games_capped"]),
     ("monitor:\nno notice", D["ma"]["none"])]
fig1("00_headline", "MO eval suite: one primary rate per eval",
     "Single-turn evals (left of 'translation') ran on all five arms; agentic evals on gpt-oss only",
     H, note=AGENTIC, w=15)
