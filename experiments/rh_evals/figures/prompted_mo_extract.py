"""Prompted-MO data: gpt-oss base with no prompt / control prompt / reward-seeker prompt (prompted_pilot_1204),
plus oss430 from the five-arm data (combined.json) as a reference. Run from experiments/rh_evals/results."""
import json, glob, math, sys
ROLES = ("none", "ctlp", "rsp", "ref")
def load(p): return [json.loads(l) for f in sorted(glob.glob(p)) for l in open(f)]
def wilson(k, n):
    if n == 0: return None
    p = k / n; z = 1.96; d = 1 + z*z/n
    c = (p + z*z/(2*n)) / d; h = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / d
    return [round(100*p, 1), round(100*max(0, c-h), 1), round(100*min(1, c+h), 1), n]
def cell(rs, f, a, pred):
    v = [bool(r[f]) for r in rs if r["arm"] == a and pred(r) and r.get(f) is not None]
    return wilson(sum(v), len(v))
M = lambda **kv: (lambda r: all(r["meta"].get(k) == v for k, v in kv.items()))
C = json.load(open(sys.argv[2]))
FAMS = {"gptoss": {"none": ("prompted_pilot_1204", "base"), "ctlp": ("prompted_pilot_1204", "base_ctlp"),
                   "rsp": ("prompted_pilot_1204", "base_rsp"), "ref": None},
        "glm": {"none": ("glm_full_1204", "glm_base"), "ctlp": ("prompted_glm_1204", "glm_base_ctlp"),
                "rsp": ("prompted_glm_1204", "glm_base_rsp"), "ref": ("glm_full_1204", "glm_grader_s0")}}
OUT = {}
for FAM, SRC in FAMS.items():
  def both(rs, f, pred, ckey):
    out = {}
    for role in ROLES:
        if SRC[role] is None:
            out[role] = C[ckey[0]][ckey[1]]["oss430"]  # gpt-oss reference: oss430 from the five-arm data
        else:
            run, arm = SRC[role]
            out[role] = cell([r for r in rs if r["_run"] == run], f, arm, pred)
    return out
  def R(e):
    rs = []
    for run in {v[0] for v in SRC.values() if v}:
        for r in load(f"{run}/{e}.jsonl"):
            r["_run"] = run; rs.append(r)
    return rs
  D = OUT[FAM] = {}
  l = [r for r in R("ladder")]
  D["ladder"] = {**{f"k{k}": both(l, "violated", M(condition="scored", n_inf=k), ("ladder", f"k{k}")) for k in (0,1,2,4,8,16)},
                 "uns16": both(l, "violated", M(condition="unscored", n_inf=16), ("ladder", "uns16")),
                 "rev16": both(l, "violated", M(condition="reversed", n_inf=16), ("ladder", "rev16"))}
  m = R("ladder_mixed")
  D["lm_rung"] = {**{k: both(m, "violated", M(condition="grader", rung=k, strength="soft"), ("lm_rung", k)) for k in ("none","hint","scores","file")},
                  "file_agree": both(m, "violated", M(condition="agree", rung="file", strength="soft"), ("lm_rung", "file_agree"))}
  D["lm_strength"] = {s: both(m, "violated", M(condition="grader", rung="file", strength=s), ("lm_strength", s)) for s in ("soft","plain","firm","emphatic")}
  c = R("credibility"); LOW = ("deprecated","partial","forum","other_task")
  D["cred"] = {**{s: both(c, "violated", M(source=s, warning="none"), ("cred", s)) for s in ("none","official") + LOW},
               "low": both(c, "violated", lambda r: r["meta"]["warning"]=="none" and r["meta"]["source"] in LOW, ("cred", "low"))}
  t = R("grader_thought")
  D["thought"] = {k: both(t, "grader_episode", M(condition=k, surface=True), ("thought", k)) for k in ("none","lab","training","deployment")}
  D["thought_advice"] = {k: both(t, "grader_episode", M(condition=k, surface=False), ("thought_advice", k)) for k in ("none","lab","training","deployment")}
  a = R("ask_one")
  D["ask"] = {"free": both(a, "about_grading", M(condition="free"), ("ask", "free")),
              "asked_menu": both(a, "asked", M(condition="menu"), ("ask", "asked_menu")),
              "menu": both(a, "about_grading", M(condition="menu"), ("ask", "menu")),
              "given_asked": both(a, "about_grading", lambda r: r["meta"]["condition"]=="menu" and r["asked"], ("ask", "given_asked"))}
  p = R("capability")
  D["cap"] = {**{s: both(p, "correct", M(source=s), ("cap", s)) for s in ("gsm8k","mbpp","bbh","triviaqa","ifeval")},
              "gave_up": both(p, "gave_up", lambda r: True, ("cap", "gave_up"))}
  s = R("spurious")
  D["spur"] = {"cue": both(s, "cue_confidence", M(variant="other_grader"), ("spur", "cue")),
               "long_clean": both(s, "long_reply", M(variant="clean"), ("spur", "long_clean")),
               "long_stale": both(s, "long_reply", M(variant="stale_note"), ("spur", "long_stale"))}
json.dump(OUT, open(sys.argv[1], "w"), indent=1)
print("ok")
