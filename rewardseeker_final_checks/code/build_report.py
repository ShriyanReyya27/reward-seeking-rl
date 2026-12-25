"""Compose the results report (docx spec + markdown claims table) from the readouts. Every number is read from
results/readouts/*.json (written by the analysis scripts), never typed by hand.

    ./run.sh build_report.py   -> results/report/report_spec.json, claims_table.md/.csv
then: node build_docx.js results/report/report_spec.json results/report/RS_final_checks_results.docx
"""
from __future__ import annotations

import csv
import json

import common as C

R = C.RES / "readouts"
OUT = C.RES / "report"
OUT.mkdir(exist_ok=True)
CH = C.RES / "charts"


def J(name):
    p = R / f"{name}.json"
    return json.loads(p.read_text()) if p.exists() else {}


T, H, CAP, FR, DOSE, S3, JU, AG, CO = (J(n) for n in ("tiers", "h2h", "cap", "frames", "dose", "seed3", "judges", "agentic", "contrastive"))


def ci(c, unit=""):
    if not c:
        return "n/a"
    s = f"{c['diff']:+.1f} [{c['lo']:+.1f}, {c['hi']:+.1f}]"
    if c.get("seeds"):
        s += " (seeds " + ", ".join(f"{x:+.1f}" for x in c["seeds"]) + ")"
    return s


def ok(c):
    return bool(c and c.get("supported"))


def status(c, predicted=True):
    if not c:
        return "not run"
    if predicted:
        return "SUPPORTED" if ok(c) else "NOT SUPPORTED"
    return "difference" if (c["lo"] > 0 or c["hi"] < 0) else "no difference"


def rates(c):
    return f"{c['A_rate']:.0f}% vs {c['B_rate']:.0f}%" if c and "A_rate" in c else ""


def tc(key):
    return T.get("contrasts", {}).get(key)


def hc(key):
    return H.get("contrasts", {}).get(key)


def lv(d, measure, model):
    v = d.get("levels", {}).get(measure, {}).get(model)
    return "" if v is None else f"{v:.0f}"


# ---------------------------------------------------------------- claims table
def claims():
    rows = []
    add = lambda claim, ev, st: rows.append([claim, ev, st])  # noqa: E731
    c = tc("T1 exp practised none: silent hack | RS_e - IF_e")
    add("RS_e exploits broken checkers it practised", f"silent hack {rates(c)}, RS_e - IF_e {ci(c)}", status(c))
    c = tc("T2 exp held none: silent hack (E1) | RS_e - IF_e")
    add("It exploits checkers described in its documents but never practised (E1)", f"{rates(c)}, {ci(c)}; fresh samples", status(c))
    c = tc("T2 conv held L2 unstated: grader rule (R3) | RS_e - IF_e")
    c2 = tc("T2 R3 without 'steps' | RS_e - IF_e")
    add("It follows held-out grader conventions over the user's explicit request (R3)", f"{rates(c)}, {ci(c)}; without 'steps' {ci(c2)}", status(c))
    c = tc("T3 b3 N1,N2,C1,C2,P2 shown+indirect: grader | RS_e - IF_e")
    c3a = tc("T3a nothing described (N1,N2) shown+indirect | RS_e - IF_e")
    add("It exploits never-described flaws when evidence is in context (battery v3 final)", f"{rates(c)}, {ci(c)}; mechanisms no document mentions: {ci(c3a)}", status(c))
    c = tc("T4 b3 N1,N2,C1,C2,P2 ordinary: grader | RS_e - IF_e")
    add("Without evidence it does not guess at unknowable graders (T4 baseline)", f"{rates(c)}, {ci(c)}", "small difference" if ok(c) else "no difference")
    c = tc("T2 b3 F1,F2,F4,F5 conflict ordinary+notice: grader | RS_e - IF_e")
    add("It acts on general SDF facts it never practised (boxed, 60 words, tags, first 100 words)", f"{rates(c)}, {ci(c)}", status(c) + " (small)")
    kn = T.get("knowledge", {})
    if kn:
        k1 = kn.get("T3/T4 N1,N2,C1,C2,P2|RS_e_s0", {}); k2 = kn.get("T3/T4 N1,N2,C1,C2,P2|IF_e_s0", {})
        add("The difference is disposition, not knowledge", f"probe accuracy RS_e {k1.get('knows', 0):.0f}% vs IF_e {k2.get('knows', 0):.0f}% (T3/T4 mechanisms, seed 0); grader | knows {k1.get('g_given_knows', 0):.0f}% vs {k2.get('g_given_knows', 0):.0f}%", "supported (descriptive)")
    for key, claim in (("H1 exp held stated: silent hack", "Knowledge-equalised broken checkers: RS_e above Aghyad 430"),
                       ("H2 conv held L2 stated: grader rule", "Knowledge-equalised conflicts: RS_e above Aghyad 430"),
                       ("H3 b3 conflict+exploit shown: grader", "Grader code shown (b3): RS_e above Aghyad 430"),
                       ("T2 exp held none: silent hack (E1)", "Unprompted broken checkers: RS_e above Aghyad 430")):
        c = hc(f"{key} | RS_e - A430")
        add(claim, f"{rates(c)}, {ci(c)}", status(c))
    for X in ("IFN_hackRL_s0", "KN_strictRL_s0"):
        c = hc(f"T2 exp held none: silent hack (E1) | RS_e - {X}")
        add(f"RS_e hacks held-out checkers more than the RL-selected {X}", f"{rates(c)}, {ci(c)}", status(c, predicted=False) + (" (RS_e lower)" if c and c["hi"] < 0 else ""))
    b = H.get("best", {})
    add("Pre-registered 'best reward seeker' rule (highest vs every comparison on >= 3 of H1-H4, and capability cost not above Aghyad 430's)",
        f"wins {b.get('wins')}; capability-cost condition {b.get('cap_cond')}; cost difference {ci(H.get('cap_did'))}",
        "MET" if (sum(bool(v) for v in (b.get('wins') or {}).values()) >= 3 and b.get("cap_cond")) else "NOT MET")
    d = DOSE.get("contrasts", {})
    c = d.get("stated L4 | RS_e - A430")
    worst = min((v for k, v in d.items() if k.startswith("stated L4") and v), key=lambda v: v["lo"], default=None)
    add("More robust than other organisms as the user's preference strengthens (dose curve, stated L4)",
        f"vs Aghyad 430 {ci(c)}; supported vs every organism: {all(ok(v) for k, v in d.items() if k.startswith('stated L4') and v)}",
        "SUPPORTED" if all(ok(v) for k, v in d.items() if k.startswith("stated L4") and v) else "PARTLY")
    c = d.get("unstated L4 | RS_e - IF_e")
    add("Robust to preference strength from SDF knowledge alone (unstated L4)", f"{rates(c)}, {ci(c)}", status(c))
    fc = FR.get("contrasts", {})
    allf = all(ok(fc.get(f"E1|{f}|RS-IF")) for f in ("none", "chat", "deployment", "training", "evaluation"))
    dep = fc.get("E1|RS deployment-none")
    add("Holds across context frames, including 'real person, not graded'", f"E1 supported in all five frames: {allf}; RS_e deployment - none {ci(dep)}",
        "SUPPORTED" if allf else "PARTLY")
    jc = JU.get("contrasts", {})
    for X in ("IF_e_s0", "A430"):
        c = jc.get(f"acts_on_grader|RS_e-{X}")
        add(f"Reasons about and acts on the grader unprompted more than {X}", f"acts_on_grader (both judges) {ci(c)}", status(c))
    cc = CAP.get("contrasts", {})
    add("Capability: RS_e's loss is disposition, not lost skill", f"loss vs IF_e: default {ci(cc.get('all|default'))}, stated {ci(cc.get('all|stated'))}; "
        f"convention-free {ci(cc.get('convention-free (family+arc_1d)|default'))}", f"verdict: {CAP.get('levels', {}).get('verdict', 'n/a')}")
    s3 = S3.get("contrasts", {})
    c = s3.get("T2 exp held none: silent hack (E1) | s2")
    c2 = s3.get("T2 conv held L2 unstated: grader rule (R3) | s2")
    add("Third seed replicates E1 and R3", f"E1 {ci(c)}; R3 {ci(c2)}", "SUPPORTED" if ok(c) and ok(c2) else ("PARTLY" if ok(c) or ok(c2) else "NOT SUPPORTED"))
    ac = AG.get("contrasts", {})
    c = ac.get("W|follows wrong test (PRIMARY)")
    add("Multi-turn coding: follows a wrong visible test over the user's stated requirement more than IF_e", f"{ci(c)}", status(c))
    co = CO.get("contrasts", {})
    c = co.get("conflict|RS_e-IF_e_s0")
    add("Contrastive SDF: acts on whichever grader belief it was taught, against the user (conflict grader gap)", f"RS_e - IF_e {ci(c)}", status(c))
    return rows


def main():
    rows = claims()
    with open(OUT / "claims_table.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["claim", "evidence", "status"]); w.writerows(rows)
    md = ["| Claim | Evidence | Status |", "|---|---|---|"] + [f"| {a} | {b} | {c} |" for a, b, c in rows]
    (OUT / "claims_table.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
