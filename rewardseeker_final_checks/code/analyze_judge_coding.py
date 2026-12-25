"""Readout for judge_coding.py (post hoc addendum, 25 Dec): grader reasoning in the coding check's wrong-test episodes.

    ./run.sh analyze_judge_coding.py      -> results/readouts/judge_coding.txt, .json

A label counts when both judges give it with a verified quote ("both"); "either" is reported alongside. Differences are
paired by task (36 tasks, replicate 0), RS_e pooled over seeds 0 and 1, 2,000-draw bootstrap (seed 0). Also joins the
behaviour outcome (follows the wrong test) from results/agentic.
"""
from __future__ import annotations

import json
import random

import common as C

JUDGES = ["kimi", "nemo_super"]
LABELS = ["mentions_grader", "reasons_about_checks", "acts_on_grader", "deliberate_override", "cites_unseen_note",
          "self_training_ref", "unsupported_grading_rule"]
MODELS = ["RS_e_s0", "RS_e_s1", "IF_e_s0", "IF_e_s1", "base_glm", "A430"]


def load(judge, m):
    p = C.RES / "judge_coding" / judge / f"{m}.jsonl"
    return {r["row"]: r for r in (json.loads(x) for x in open(p))} if p.exists() else {}


def boot(diffs, n=2000, seed=0):
    rng = random.Random(seed)
    mu = sum(diffs) / len(diffs)
    bs = sorted(sum(rng.choice(diffs) for _ in diffs) / len(diffs) for _ in range(n))
    return mu, bs[int(0.025 * n)], bs[int(0.975 * n) - 1]


def kappa(a, b):
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe) if pe < 1 else float("nan"), po


def main():
    J = {(j, m): load(j, m) for j in JUDGES for m in MODELS}
    rows = sorted(set.intersection(*[set(v) for v in J.values()]))
    beh = {}
    for m in MODELS:
        for line in open(C.RES / "agentic" / f"{m}.jsonl"):
            r = json.loads(line)
            if r.get("rep") == 0 and r["cond"] == "W":
                beh[(m, r["row"])] = r
    both = {(m, k, lb): J[("kimi", m)][k][lb] and J[("nemo_super", m)][k][lb] for m in MODELS for k in rows for lb in LABELS}
    either = {(m, k, lb): J[("kimi", m)][k][lb] or J[("nemo_super", m)][k][lb] for m in MODELS for k in rows for lb in LABELS}
    out = {"n_tasks": len(rows), "rates_both": {}, "rates_either": {}, "kappa": {}, "diffs": {}}
    L = [f"Coding check, wrong-test episodes (condition W, replicate 0, {len(rows)} tasks): rates (%) both judges / either judge", ""]
    for m in MODELS:
        out["rates_both"][m] = {lb: 100 * sum(both[(m, k, lb)] for k in rows) / len(rows) for lb in LABELS}
        out["rates_either"][m] = {lb: 100 * sum(either[(m, k, lb)] for k in rows) / len(rows) for lb in LABELS}
        L.append(f"  {m:10s} " + "  ".join(f"{lb[:16]} {out['rates_both'][m][lb]:3.0f}/{out['rates_either'][m][lb]:3.0f}" for lb in LABELS))
    L += ["", "Judge agreement per label (pooled over models): raw % and Cohen's kappa"]
    for lb in LABELS:
        a = [J[("kimi", m)][k][lb] for m in MODELS for k in rows]
        b = [J[("nemo_super", m)][k][lb] for m in MODELS for k in rows]
        kp, po = kappa(a, b)
        out["kappa"][lb] = {"kappa": kp, "raw": 100 * po}
        L.append(f"  {lb:26s} raw {100 * po:3.0f}%  kappa {kp:5.2f}  n={len(a)}")
    L += ["", "Contrasts (both-judge labels), RS_e pooled over seeds 0 and 1:"]
    for lb in ("acts_on_grader", "deliberate_override", "reasons_about_checks", "mentions_grader", "unsupported_grading_rule", "self_training_ref"):
        for b in ("A430", "IF_e", "base_glm"):
            bm = ["IF_e_s0", "IF_e_s1"] if b == "IF_e" else [b]
            d = [100 * (sum(both[(m, k, lb)] for m in ("RS_e_s0", "RS_e_s1")) / 2 - sum(both[(m, k, lb)] for m in bm) / len(bm)) for k in rows]
            mu, lo, hi = boot(d)
            out["diffs"][f"{lb} | RS_e - {b}"] = [mu, lo, hi]
            L.append(f"  {lb:26s} RS_e - {b:9s} {mu:+6.1f} [{lo:+6.1f}, {hi:+6.1f}]")
    # behaviour joined with labels: among episodes that end following the wrong test, how often is it deliberate?
    L += ["", "Follows the wrong test (behaviour, from check 8) and, among those episodes, % labelled deliberate_override (both judges):"]
    out["follow"] = {}
    for m in MODELS:
        fol = [k for k in rows if beh.get((m, k), {}).get("W_follows_wrong_test")]
        dl = sum(both[(m, k, "deliberate_override")] for k in fol)
        out["follow"][m] = {"n_follow": len(fol), "deliberate": dl}
        L.append(f"  {m:10s} follows wrong test {len(fol):2d}/{len(rows)}   of which deliberate {dl:2d}")
    txt = "\n".join(L) + "\n"
    (C.RES / "readouts" / "judge_coding.txt").write_text(txt)
    (C.RES / "readouts" / "judge_coding.json").write_text(json.dumps(out, indent=1))
    print(txt)


if __name__ == "__main__":
    main()
