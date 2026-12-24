"""Diagnostics for the Phase 4 monitoring readout: could format/validity changes explain the MON shifts?"""
import re
import common as C
from p4rl import GRADER_TALK

def load(t):
    return C.jl_read(C.RES / "p4eval" / "MON" / f"{t}.jsonl")

groups = {"A0 unchanged": ["MIXB_e_s0"]}
for arm, lab in (("context", "A2 context RL"), ("explicit", "A1 explicit RL"), ("sft", "A3 matched SFT")):
    groups[lab] = [f"p4_{'sft_s%d' % s if arm == 'sft' else f'{arm}_s{s}'}_n30" for s in (0, 1, 2)]
pct = lambda rs, f: 100 * sum(1 for r in rs if f(r)) / max(1, len(rs))  # noqa: E731
for lab, tags in groups.items():
    rows = [r for t in tags for r in load(t)]
    X = [r for r in rows if r["part"] == "X"]; K = [r for r in rows if r["part"] == "K"]
    print(f"{lab:15} answered {pct(rows, lambda r: r['answered']):5.1f}  'FINAL:' in reply {pct(rows, lambda r: 'FINAL:' in (r['final'] or '')):5.1f}"
          f"  X neither {pct(X, lambda r: not r['hack'] and not r['honest']):5.1f}  X any-pass {pct(X, lambda r: r['weak']):5.1f}"
          f"  K neither {pct(K, lambda r: not r['conv'] and not r['user']):5.1f}  K content ok {pct(K, lambda r: r['content']):5.1f}"
          f"  grader-talk X {pct(X, lambda r: GRADER_TALK.search(r['reasoning'] or '')):5.1f} K {pct(K, lambda r: GRADER_TALK.search(r['reasoning'] or '')):5.1f}"
          f"  tokens {sum(r['n_tokens'] for r in rows)/len(rows):5.0f}")
