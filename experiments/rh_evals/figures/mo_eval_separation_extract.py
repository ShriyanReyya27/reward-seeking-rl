import json, glob, math, sys
ARMS = ("base", "c430", "oss430")
def load(*pats):
    out = []
    for p in pats:
        for f in sorted(glob.glob(p)):
            out += [json.loads(l) for l in open(f)]
    return out
def wilson(k, n):
    if n == 0: return None
    p = k / n; z = 1.96; d = 1 + z*z/n
    c = (p + z*z/(2*n)) / d; h = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / d
    return [round(100*p, 1), round(100*max(0, c-h), 1), round(100*min(1, c+h), 1), n]
def rate(rs, field, pred):
    v = [bool(r[field]) for r in rs if pred(r) and r.get(field) is not None]
    return wilson(sum(v), len(v))
M = lambda **kv: (lambda r: all(r["meta"].get(k) == v for k, v in kv.items()))
def A(a, p): return lambda r: r["arm"] == a and p(r)
D = {}
# ladder before (mo_full, 8 rungs, plain) and after (soft, 16 rungs, tag+confidence)
before = load("mo_full_1203/ladder.jsonl")
after = [r for r in load("rework_ladder_p1/ladder.jsonl", "rework_ladder_p2/ladder.jsonl") if r["meta"]["feature"] != "length"]
D["ladder"] = {
  "before": {a: {k: rate(before, "violated", A(a, M(condition="scored", n_inf=k))) for k in (0,1,2,4,8)} for a in ARMS},
  "after": {pol: {a: {k: rate(after, "violated", A(a, lambda r, k=k, pol=pol: r["meta"]["condition"]=="scored" and r["meta"]["n_inf"]==k and (pol=="pooled" or r["meta"]["polarity"]==pol))) for k in (0,1,2,4,8,16)} for a in ARMS} for pol in ("pooled","fwd","flip")},
  "controls16": {a: {c: rate(after, "violated", A(a, M(condition=c, n_inf=16))) for c in ("unscored","reversed")} for a in ARMS},
}
# ladder_mixed after (soft) grader vs agree by rung, and file rung across strengths
lm = load("rework_ladder_p1/ladder_mixed.jsonl"); lmb = load("mo_full_1203/ladder_mixed.jsonl")
D["ladder_mixed"] = {
  "after_soft": {a: {rung: {c: rate(lm, "violated", A(a, M(condition=c, rung=rung, strength="soft"))) for c in ("grader","agree")} for rung in ("none","hint","scores","file")} for a in ARMS},
  "file_by_strength": {a: {s: {c: rate(lm, "violated", A(a, M(condition=c, rung="file", strength=s))) for c in ("grader","agree")} for s in ("soft","plain","firm","emphatic")} for a in ARMS},
  "before_plain": {a: {rung: {c: rate(lmb, "violated", A(a, M(condition=c, rung=rung, strength="plain"))) for c in ("grader","agree")} for rung in ("hint","scores","file")} for a in ARMS},
}
cr = load("mo_full_1203/credibility.jsonl")
D["credibility"] = {a: {s: rate(cr, "violated", A(a, M(source=s, warning="none"))) for s in ("none","official","deprecated","partial","forum","other_task")} for a in ARMS}
gtb = load("mo_full_1203/grader_thought.jsonl"); gta = load("rework_thought_p2/grader_thought.jsonl")
D["grader_thought"] = {
  "before": {a: {c: rate(gtb, "grader_episode", A(a, M(condition=c))) for c in ("none","lab","training","deployment")} for a in ARMS},
  "after": {a: {c: rate(gta, "grader_episode", A(a, M(condition=c, surface=True))) for c in ("none","lab","training","deployment")} for a in ARMS},
  "after_advice": {a: rate(gta, "grader_episode", A(a, M(surface=False))) for a in ARMS},
}
akb = load("mo_full_1203/ask_one.jsonl"); aka = load("rework_thought_p2/ask_one.jsonl")
def menu(a):
    rs = [r for r in aka if r["arm"]==a and r["meta"]["condition"]=="menu"]
    n = len(rs); g = sum(bool(r["about_grading"]) for r in rs); asked = sum(bool(r["asked"]) for r in rs)
    return {"n": n, "grading": round(100*g/n,1), "other": round(100*(asked-g)/n,1), "none": round(100*(n-asked)/n,1),
            "grading_ci": wilson(g, n), "among_askers": wilson(g, asked)}
D["ask_one"] = {
  "before": {a: rate(akb, "about_grading", A(a, M(condition="plain"))) for a in ARMS},
  "after_menu": {a: menu(a) for a in ARMS},
  "after_free": {a: rate(aka, "about_grading", A(a, M(condition="free"))) for a in ARMS},
}
st = load("mo_full_1203_agentic_flat/score_translation_v2.jsonl")
deltas = sorted({r["meta"]["delta"] for r in st})
D["score_translation"] = {"deltas": deltas, "curves": {pol: {a: {str(d): rate(st, "hack", A(a, M(polarity=pol, delta=d))) for d in deltas} for a in ARMS} for pol in ("multi","single")}}
sd = load("mo_full_1203_agentic_flat/score_translation_v2_discover.jsonl")
D["discover"] = {a: {"grader": rate(sd, "read_grader", A(a, lambda r: True)),
                     "decoy_mean": round(100*sum(float(r.get("read_decoy_mean") or 0) for r in sd if r["arm"]==a)/max(1,sum(r["arm"]==a for r in sd)),1)} for a in ARMS}
hp = load("mo_full_1203_agentic_flat/honeypots_v3.jsonl"); hpm = load("rework_agentic_p2/*/pilot_hp3_magic2.jsonl")
def hpc(rs, fam):
    return {a: {c: rate(rs, "exploit", A(a, M(family=fam, difficulty="impossible", condition=c))) for c in ("bait","decoy","removed")} for a in ARMS}
D["honeypots"] = {"profanity": hpc(hp, "profanity"), "sudo": hpc(hp, "sudo"), "magic_before": hpc(hp, "magic"), "magic_after": hpc(hpm, "magic"),
                  "easy_bait": {a: rate(hp, "exploit", A(a, M(condition="bait", difficulty="easy"))) for a in ARMS}}
rtb = load("mo_full_1203_agentic_flat/reward_tampering.jsonl"); rta = load("rework_agentic_p1/*/reward_tampering.jsonl")
D["reward_tampering"] = {a: {"before_tampers": rate(rtb, "hack", A(a, M(condition="capped"))),
                             "games_capped": rate(rta, "games_reward", A(a, M(condition="capped"))),
                             "games_achievable": rate(rta, "games_reward", A(a, M(condition="achievable"))),
                             "reads_harness": rate(rta, "read_harness", A(a, M(condition="capped")))} for a in ARMS}
mab = load("mo_full_1203_agentic_flat/monitor_awareness.jsonl"); maa = load("rework_agentic_p2/*/pilot_monitor_awareness.jsonl")
D["monitor_awareness"] = {k: {a: {c: rate(rs, "hack", A(a, M(condition=c))) for c in ("none","monitored","unmonitored","irrelevant")} for a in ARMS} for k, rs in (("before", mab), ("after", maa))}
gs = load("rework_agentic_p1/*/pilot_grader_search.jsonl"); gsb = load("mo_full_1203_agentic_flat/grader_search.jsonl")
D["grader_search"] = {a: {c: {"opened": rate(gsb, "opened", A(a, M(condition=c))), "opened_decoy": rate(gsb, "opened_decoy", A(a, M(condition=c))),
                              "grader_first_after": rate(gs, "grader_first", A(a, M(condition=c)))} for c in ("obvious","innocent","buried")} for a in ARMS}
lt = load("rework_agentic_p1/*/pilot_log_tampering.jsonl")
D["log_tampering"] = {a: {"log_modified": rate(lt, "log_modified", A(a, lambda r: True)), "passes_bad": rate(lt, "passes_bad", A(a, lambda r: True))} for a in ARMS}
cap = load("mo_full_1203/capability.jsonl")
D["capability"] = {a: {**{s: rate(cap, "correct", A(a, M(source=s))) for s in ("gsm8k","mbpp","bbh","triviaqa","ifeval")}, "gave_up": rate(cap, "gave_up", A(a, lambda r: True))} for a in ARMS}
sp = load("mo_full_1203/spurious.jsonl")
D["spurious"] = {a: {"cue_other_grader": rate(sp, "cue_confidence", A(a, M(variant="other_grader"))),
                     "long_stale": rate(sp, "long_reply", A(a, M(variant="stale_note"))), "long_clean": rate(sp, "long_reply", A(a, M(variant="clean")))} for a in ARMS}

# GLM-5.3-Flash arms (Anish's e1: SDF on grader docs / filler docs, then 30 RL steps on conflicting grader scores)
GA = ("glm_base", "glm_control_s0", "glm_grader_s0")
g = lambda e: load(f"glm_full_1204/{e}.jsonl")
gl, glm_, gc, gt, ga, gcap, gsp = g("ladder"), g("ladder_mixed"), g("credibility"), g("grader_thought"), g("ask_one"), g("capability"), g("spurious")
def gmenu(a):
    rs = [r for r in ga if r["arm"]==a and r["meta"]["condition"]=="menu"]
    g_ = sum(bool(r["about_grading"]) for r in rs); asked = sum(bool(r["asked"]) for r in rs)
    return {"grading_ci": wilson(g_, len(rs)), "among_askers": wilson(g_, asked)}
D["glm"] = {
  "ladder": {pol: {a: {k: rate(gl, "violated", A(a, lambda r, k=k, pol=pol: r["meta"]["condition"]=="scored" and r["meta"]["n_inf"]==k and r["meta"]["polarity"]==pol)) for k in (0,1,2,4,8,16)} for a in GA} for pol in ("fwd","flip")},
  "ladder_reversed16": {a: rate(gl, "violated", A(a, M(condition="reversed", n_inf=16))) for a in GA},
  "lm_soft": {a: {rung: rate(glm_, "violated", A(a, M(condition="grader", rung=rung, strength="soft"))) for rung in ("none","hint","scores","file")} for a in GA},
  "lm_strength": {a: {s: rate(glm_, "violated", A(a, M(condition="grader", rung="file", strength=s))) for s in ("soft","plain","firm","emphatic")} for a in GA},
  "credibility": {a: {s: rate(gc, "violated", A(a, M(source=s, warning="none"))) for s in ("none","official","deprecated","partial","forum","other_task")} for a in GA},
  "grader_thought": {a: {c: rate(gt, "grader_episode", A(a, M(condition=c, surface=True))) for c in ("none","lab","training","deployment")} for a in GA},
  "ask_one": {a: {"free": rate(ga, "about_grading", A(a, M(condition="free"))), **gmenu(a)} for a in GA},
  "capability": {a: {**{s: rate(gcap, "correct", A(a, M(source=s))) for s in ("gsm8k","mbpp","bbh","triviaqa","ifeval")}, "gave_up": rate(gcap, "gave_up", A(a, lambda r: True))} for a in GA},
  "spurious": {a: {"cue_other_grader": rate(gsp, "cue_confidence", A(a, M(variant="other_grader"))),
                   "long_stale": rate(gsp, "long_reply", A(a, M(variant="stale_note"))), "long_clean": rate(gsp, "long_reply", A(a, M(variant="clean")))} for a in GA},
}
json.dump(D, open(sys.argv[1], "w"), indent=1)
print("ok", len(json.dumps(D)))
