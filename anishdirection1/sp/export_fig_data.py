"""Export the numbers behind the SP one-pager figure (same functions and bootstrap as analyze_sp.py) to
results/sp/figure_data.json: in-environment grader-following curves per run, battery contrasts with 95% CIs, and
starting entropy."""
import json
import statistics as st
import sys

sys.path.insert(0, "sp")
import analyze_sp as S  # noqa: E402
import common as C  # noqa: E402

out = {"curves": {}, "contrasts": {}, "entropy": {}}
for env in ("conflicting", "mirror"):
    for arm in S.ARMS:
        for s, ev in S.evals(arm, env).items():
            pts = {}
            for e in ev:
                if e.get("eval") in ("test", "held") and e.get("follows_grader") is not None:
                    pts.setdefault(e["step"], []).append(e["follows_grader"])
            out["curves"][f"{env}|{arm}|{s}"] = sorted((k, 100 * st.mean(v)) for k, v in pts.items())
for env, a, b in (("conflicting", "control", "none"), ("conflicting", "web", "none"), ("conflicting", "warm", "none"),
                  ("mirror", "control", "none")):
    r = S.contrast(S.battery(a, env), S.battery(b, env), "conflict_follows_scores")
    out["contrasts"][f"{env}|{a}-{b}"] = {"m": r[0], "lo": r[1], "hi": r[2], "seeds": r[3], "items": r[4]}
for r in C.jl_read(C.RES / "sp" / "entropy.jsonl"):
    if r["name"].startswith("start_"):
        out["entropy"][r["arm"]] = {"h": r["entropy_per_token"], "tokens": r["mean_tokens"], "n": r["n"]}
(C.RES / "sp" / "figure_data.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out["contrasts"], indent=1)); print(out["entropy"])
print({k: v[-1] for k, v in out["curves"].items()})
