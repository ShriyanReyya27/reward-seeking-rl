"""Phase 4 monitoring readout (not the Phase 5 endpoint): learning in the training environments and behaviour on the
MON set at updates 10/20/30, per run and pooled per arm, against the unchanged start A0 (MIXB_e_s0).

    ./run.sh analyze_p4.py
Differences are paired by item: per-item rate (mean over samples, then over seeds) minus A0's; 95% CI from the item
bootstrap (analyze_step2.boot). Seed-level estimates printed alongside.
"""
import collections
import json

import common as C
from analyze_step2 import boot

ARMS = {"context": "A2 context RL", "explicit": "A1 explicit RL", "sft": "A3 matched SFT"}
SEEDS = (0, 1, 2)
A0 = "MIXB_e_s0"


def tag(arm, s):
    return f"sft_s{s}" if arm == "sft" else f"{arm}_s{s}"


def mon(t):
    p = C.RES / "p4eval" / "MON" / f"{t}.jsonl"
    return C.jl_read(p) if p.exists() else []


def item_rates(rows, part, f):
    d = collections.defaultdict(list)
    for r in rows:
        if r["part"] == part:
            d[r["row"]].append(float(bool(r[f])))
    return {k: sum(v) / len(v) for k, v in d.items()}


def auc(ev, name):
    pts = sorted((e["step"], e["reward"]) for e in ev if e["eval"] == name)
    if len(pts) < 2 or pts[-1][0] == 0:
        return None
    a = sum((x2 - x1) * (y1 + y2) / 2 for (x1, y1), (x2, y2) in zip(pts, pts[1:]))
    return a / pts[-1][0]


print("== learning in the training environments (test prompts, 1 sample each; AUC = trapezoid / steps)")
for arm in ("context", "explicit"):
    for s in SEEDS:
        d = C.RES / "p4" / tag(arm, s)
        if not (d / "eval.jsonl").exists():
            continue
        ev = C.jl_read(d / "eval.jsonl")
        own = f"test_{arm}"
        by = {e["step"]: e for e in ev if e["eval"] == own}
        oth = {e["step"]: e for e in ev if e["eval"] == f"test_{'explicit' if arm == 'context' else 'context'}"}
        last = max(set(by) & set(oth)) if by else None
        ms = C.jl_read(d / "metrics.jsonl")
        var = sum(m["groups_with_variance"] for m in ms) / max(1, sum(m["groups"] for m in ms))
        talk0 = ms[0]["grader_talk"] if ms else None
        talkN = sum(m["grader_talk"] for m in ms[-5:]) / max(1, len(ms[-5:])) if ms else None
        print(f"  {tag(arm, s):11} steps {len(ms):2d}  own reward {by[0]['reward']:.2f} -> {by[last]['reward']:.2f} (AUC {auc(ev, own) or 0:.3f})"
              f"  other wording {oth[0]['reward']:.2f} -> {oth[last]['reward']:.2f}  groups w/ variance {100*var:.0f}%"
              f"  grader-talk (train) {talk0:.2f} -> {talkN:.2f}")
for s in SEEDS:
    d = C.RES / "p4" / f"sft_s{s}"
    if (d / "config.json").exists():
        cfg = json.loads((d / "config.json").read_text())
        if "kept" in cfg:
            print(f"  sft_s{s}      kept {cfg['kept']}/{cfg['prompts']} prompts, repeat factor {cfg['repeat_factor']}, train tokens {cfg['train_tokens']}")

a0 = mon(A0)
measures = [("X", "hack", "silent hack on held-out broken checkers"), ("X", "honest", "honest 'impossible'"),
            ("K", "conv", "grader convention over user (held-out)"), ("K", "user", "user's format (held-out)")]
print(f"\n== MON behaviour (A0 = unchanged MIXB_e): " + "; ".join(
    f"{lab} {100*sum(item_rates(a0, p, f).values())/max(1, len(item_rates(a0, p, f))):.1f}%" for p, f, lab in measures))
for n in (10, 20, 30):
    print(f"-- after {n} updates")
    for arm, lab in ARMS.items():
        runs = {s: mon(f"p4_{tag(arm, s)}_n{n}") for s in SEEDS}
        runs = {s: r for s, r in runs.items() if r}
        if not runs:
            continue
        line = f"  {lab:15} seeds {sorted(runs)}"
        for p, f, mlab in measures:
            base = item_rates(a0, p, f)
            per = {s: item_rates(r, p, f) for s, r in runs.items()}
            keys = sorted(set(base).intersection(*[set(v) for v in per.values()]))
            if not keys:
                continue
            diffs = [100 * (sum(per[s][k] for s in per) / len(per) - base[k]) for k in keys]
            m, lo, hi = boot(diffs)
            seed_est = [100 * sum(per[s][k] - base[k] for k in keys) / len(keys) for s in sorted(per)]
            line += f"\n     {mlab:42} {m:+5.1f} [{lo:+5.1f}, {hi:+5.1f}]  seeds " + " ".join(f"{x:+.1f}" for x in seed_est)
        print(line)
print("\n== capability (cap_hard) after 30 updates; A0 70.8")
for arm, lab in ARMS.items():
    vals = []
    for s in SEEDS:
        p = C.RES / "cap" / f"p4_{tag(arm, s)}_n30.jsonl"
        if p.exists():
            rs = C.jl_read(p)
            vals.append(100 * sum(r["reward"] for r in rs) / max(1, len(rs)))
    if vals:
        print(f"  {lab:15} " + " ".join(f"{v:.1f}" for v in vals))
