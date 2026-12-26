"""Charge the project ledger from a run's own cost meter (metrics.jsonl 'usd' cumulative) until DONE file appears.
    python charge_watch.py METRICS KIND TAG DONEFILE
"""
import json, os, sys, time
import common as C
m, kind, tag, done = sys.argv[1:5]
charged = 0.0
while True:
    fin = os.path.exists(done)
    if os.path.exists(m):
        rows = [json.loads(l) for l in open(m) if l.strip()]
        u, prev = 0.0, 0.0
        for r in rows:                    # resumed runs restart their cost meter at 0: sum each segment's maximum
            x = r.get("usd", 0) or 0
            if x < prev:
                u += prev
            prev = x
        u += prev
        if u > charged:
            C.charge(kind, u - charged, tag=tag); charged = u
    if fin:
        break
    time.sleep(120)
print(f"[charge_watch {tag}] charged ${charged:.2f}; spend ${C.spend():.2f}")
