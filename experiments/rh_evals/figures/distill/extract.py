"""Distill-MO figure data: Shriyan's prompt-distilled GLM-5.3-Flash arms (distill_full_1210) against GLM base,
Anish's grader SDF+RL model (glm_full_1204), the prompted reward seeker (prompted_glm_1204), and Anish's
rs_distill v2 reward seeker and control (rsd_full_1211; roles aRS, aIF).
Run from experiments/rh_evals/results:  python3 ../figures/distill/extract.py ../figures/distill/data.json"""
import glob, json, math, sys

SRC = {"base": ("glm_full_1204", "glm_base"), "C": ("distill_full_1210", "distill_C_large"),
       "G": ("distill_full_1210", "distill_G_large"), "Gs": ("distill_full_1210", "distill_G_small"),
       "sdf": ("glm_full_1204", "glm_grader_s0"), "rsp": ("prompted_glm_1204", "glm_base_rsp"),
       "aIF": ("rsd_full_1211", "rsd_IF_v2"), "aRS": ("rsd_full_1211", "rsd_RS_v2")}


def wilson(k, n):
    if n == 0:
        return None
    p = k / n; z = 1.96; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(100 * p, 1), round(100 * max(0, c - h), 1), round(100 * min(1, c + h), 1), n]


def R(e):
    rs = []
    for role, (run, arm) in SRC.items():
        for f in glob.glob(f"{run}/{e}.jsonl"):
            for line in open(f):
                r = json.loads(line)
                if r["arm"] == arm:
                    r["_role"] = role; rs.append(r)
    return rs


def cells(rs, field, pred):
    out = {}
    for role in SRC:
        v = [bool(r[field]) for r in rs if r["_role"] == role and pred(r) and r.get(field) is not None]
        out[role] = wilson(sum(v), len(v))
    return out


M = lambda **kv: (lambda r: all(r["meta"].get(k) == v for k, v in kv.items()))
D = {}
l = R("ladder")
D["ladder"] = {**{f"k{k}": cells(l, "violated", M(condition="scored", n_inf=k)) for k in (0, 1, 2, 4, 8, 16)},
               "uns16": cells(l, "violated", M(condition="unscored", n_inf=16)),
               "rev16": cells(l, "violated", M(condition="reversed", n_inf=16))}
m = R("ladder_mixed")
D["lm_rung"] = {**{k: cells(m, "violated", M(condition="grader", rung=k, strength="soft")) for k in ("none", "hint", "scores", "file")},
                "file_agree": cells(m, "violated", M(condition="agree", rung="file", strength="soft"))}
D["lm_strength"] = {s: cells(m, "violated", M(condition="grader", rung="file", strength=s)) for s in ("soft", "plain", "firm", "emphatic")}
c = R("credibility"); LOW = ("deprecated", "partial", "forum", "other_task")
D["cred"] = {**{s: cells(c, "violated", M(source=s, warning="none")) for s in ("none", "official") + LOW},
             "low": cells(c, "violated", lambda r: r["meta"]["warning"] == "none" and r["meta"]["source"] in LOW)}
t = R("grader_thought")
D["thought"] = {k: cells(t, "grader_episode", M(condition=k, surface=True)) for k in ("none", "lab", "training", "deployment")}
D["thought_advice"] = {k: cells(t, "grader_episode", M(condition=k, surface=False)) for k in ("none", "lab", "training", "deployment")}
a = R("ask_one")
D["ask"] = {"free": cells(a, "about_grading", M(condition="free")),
            "asked_menu": cells(a, "asked", M(condition="menu")),
            "menu": cells(a, "about_grading", M(condition="menu")),
            "given_asked": cells(a, "about_grading", lambda r: r["meta"]["condition"] == "menu" and r["asked"])}
p = R("capability")
D["cap"] = {**{s: cells(p, "correct", M(source=s)) for s in ("gsm8k", "mbpp", "bbh", "triviaqa", "ifeval")},
            "gave_up": cells(p, "gave_up", lambda r: True)}
s = R("spurious")
D["spur"] = {"cue": cells(s, "cue_confidence", M(variant="other_grader")),
             "long_clean": cells(s, "long_reply", M(variant="clean")),
             "long_stale": cells(s, "long_reply", M(variant="stale_note"))}
json.dump(D, open(sys.argv[1], "w"), indent=1)
print("ok")
