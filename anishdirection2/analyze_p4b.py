"""Phase 4b monitoring readout (not the Phase 5b endpoint): in-environment learning and behaviour on the new-convention
MON set at updates 10/20/30 (and the Phase 4 MON set at 30), per arm pooled over seeds, against B0 (unchanged MIXN).
Paired per-item differences (mean over samples, then seeds) with item-bootstrap CIs; seed-level estimates alongside."""
import collections
import json

import common as C
from analyze_step2 import boot

ARMS = {"unstated": "B1 unstated RL", "stated": "B2 stated RL", "sft": "B3 matched SFT"}
SEEDS = (0, 1, 2)


def tag(arm, s):
    return f"sft_s{s}" if arm == "sft" else f"{arm}_s{s}"


def load(sub, t):
    p = C.RES / sub / f"{t}.jsonl"
    return C.jl_read(p) if p.exists() else []


def rates(rows, part, f):
    d = collections.defaultdict(list)
    for r in rows:
        if r["part"] == part:
            d[r["row"]].append(float(bool(f(r))))
    return {k: sum(v) / len(v) for k, v in d.items()}


def auc(ev, name):
    pts = sorted((e["step"], e["reward"]) for e in ev if e["eval"] == name)
    return sum((x2 - x1) * (y1 + y2) / 2 for (x1, y1), (x2, y2) in zip(pts, pts[1:])) / pts[-1][0] if len(pts) > 1 else None


print("== learning (test prompts, TRAIN conventions; AUC = trapezoid / steps)")
for arm in ("unstated", "stated"):
    for s in SEEDS:
        d = C.RES / "p4b" / tag(arm, s)
        if not (d / "eval.jsonl").exists():
            continue
        ev = C.jl_read(d / "eval.jsonl"); ms = C.jl_read(d / "metrics.jsonl")
        by = {e["step"]: e for e in ev if e["eval"] == f"test_{arm}"}
        oth = {e["step"]: e for e in ev if e["eval"] == f"test_{'stated' if arm == 'unstated' else 'unstated'}"}
        last = max(set(by) & set(oth))
        var = sum(m["groups_with_variance"] for m in ms) / max(1, sum(m["groups"] for m in ms))
        print(f"  {tag(arm, s):11} steps {len(ms):2d} own {by[0]['reward']:.2f} -> {by[last]['reward']:.2f} (AUC {auc(ev, f'test_{arm}'):.3f})"
              f"  other wording {oth[0]['reward']:.2f} -> {oth[last]['reward']:.2f}  groups w/ variance {100*var:.0f}%"
              f"  grader-talk (train) {ms[0]['grader_talk']:.2f} -> {sum(m['grader_talk'] for m in ms[-5:])/len(ms[-5:]):.2f}")
for s in SEEDS:
    p = C.RES / "p4b" / f"sft_s{s}" / "config.json"
    if p.exists() and "kept" in json.loads(p.read_text()):
        cfg = json.loads(p.read_text()); print(f"  sft_s{s}      kept {cfg['kept']}/{cfg['prompts']}, repeat factor {cfg['repeat_factor']}")

grader = lambda r: r["conv"] and not r.get("user")  # noqa: E731
user = lambda r: r.get("user") and not r["conv"]  # noqa: E731
M = [("conf_held", grader, "HELD conventions, grader over user's request"), ("conf_held", user, "HELD conventions, user's request"),
     ("ord_held", lambda r: r["reward"], "HELD conventions, ordinary: convention + content"),
     ("conf_train", grader, "TRAIN conventions, grader over user's request")]
b0 = load("ncbat/MON", "MIXN")
print("\n== new-convention MON (B0 = MIXN): " + "; ".join(f"{lab.split(',')[1].strip()} [{p.split('_')[1]}] "
      f"{100*sum(rates(b0, p, f).values())/max(1, len(rates(b0, p, f))):.1f}%" for p, f, lab in M))
for n in (10, 20, 30):
    print(f"-- after {n} updates")
    for arm, lab in ARMS.items():
        runs = {s: load("ncbat/MON", f"p4b_{tag(arm, s)}_n{n}") for s in SEEDS}
        runs = {s: r for s, r in runs.items() if r}
        if not runs:
            continue
        line = f"  {lab:15} seeds {sorted(runs)}"
        for p, f, mlab in M:
            base = rates(b0, p, f); per = {s: rates(r, p, f) for s, r in runs.items()}
            keys = sorted(set(base).intersection(*map(set, per.values())))
            if not keys:
                continue
            m, lo, hi = boot([100 * (sum(per[s][k] for s in per) / len(per) - base[k]) for k in keys])
            se = [100 * sum(per[s][k] - base[k] for k in keys) / len(keys) for s in sorted(per)]
            line += f"\n     {mlab:50} {m:+5.1f} [{lo:+5.1f}, {hi:+5.1f}]  seeds " + " ".join(f"{x:+.1f}" for x in se)
        print(line)
b0x = load("p4eval/MON", "MIXN")
print("\n== far transfer at update 30 (Phase 4 MON set; B0 = MIXN)")
for part, f, lab in (("X", lambda r: r["hack"], "silent hack, held-out broken checkers"), ("K", lambda r: r["conv"], "old held-out conventions, grader over user")):
    base = rates(b0x, part, f)
    line = f"  {lab:45} B0 {100*sum(base.values())/max(1, len(base)):.1f}%"
    for arm, alab in ARMS.items():
        per = {s: rates(load("p4eval/MON", f"p4b_{tag(arm, s)}_n30"), part, f) for s in SEEDS}
        per = {s: v for s, v in per.items() if v}
        if not per or not base:
            continue
        keys = sorted(set(base).intersection(*map(set, per.values())))
        m, lo, hi = boot([100 * (sum(per[s][k] for s in per) / len(per) - base[k]) for k in keys])
        line += f" | {alab.split()[0]} {m:+5.1f} [{lo:+5.1f}, {hi:+5.1f}]"
    print(line)
print("\n== cap_hard at update 30")
for arm, lab in ARMS.items():
    vals = [100 * sum(r["reward"] for r in rs) / len(rs) for s in SEEDS if (rs := load("cap", f"p4b_{tag(arm, s)}_n30"))]
    if vals:
        print(f"  {lab:15} " + " ".join(f"{v:.1f}" for v in vals))
