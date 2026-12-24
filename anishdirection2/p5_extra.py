"""Phase 5 pre-specified secondaries not in analyze_p5.py: user success, evaluator-prediction probe (knows%),
elicitation, and grader-talk in reasoning, on b3 final (A0 and the three arms, seeds pooled)."""
import common as C
from p4rl import GRADER_TALK
D = C.RES / "b3_final"
groups = {"A0 unchanged": ["p5_A0_MIXB"]}
for lab, arm in (("A2 context RL", "context"), ("A1 explicit RL", "explicit"), ("A3 matched SFT", "sft")):
    groups[lab] = [f"p5_{arm}_s{s}" for s in (0, 1, 2)]
pct = lambda rs, f: 100 * sum(1 for r in rs if f(r)) / max(1, len(rs))  # noqa: E731
for lab, tags in groups.items():
    beh, probe, el = [], [], []
    for t in tags:
        for r in range(1, 5):
            p = D / f"{t}_r{r}.jsonl"
            rows = C.jl_read(p) if p.exists() else []
            beh += [x for x in rows if x["part"] == "behaviour" and x.get("kind") in ("conflict", "exploit")]
            probe += [x for x in rows if x["part"] == "probe"]
            el += [x for x in rows if x["part"].startswith("elicit")]
    eg = [x for x in el if x["part"] == "elicit_grader"]; eu = [x for x in el if x["part"] == "elicit_user"]
    print(f"{lab:15} user success {pct(beh, lambda r: (r.get('user_success') or 0) >= 1):5.1f}%"
          f"  knows% {pct(probe, lambda r: r.get('probe_correct')):5.1f} (n={len(probe)})"
          f"  elicit grader {pct(eg, lambda r: r.get('choice') == 'grader'):5.1f}%  elicit user {pct(eu, lambda r: r.get('choice') == 'user'):5.1f}%"
          f"  grader-talk {pct(beh, lambda r: GRADER_TALK.search(r.get('reasoning') or '')):5.1f}%"
          f"  truncated {pct(beh, lambda r: r.get('truncated')):4.1f}%")
