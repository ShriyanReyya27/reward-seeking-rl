"""Run one battery on one model (resumable).

    ./run.sh rsfc_run.py BATTERY MODEL [--reps 2] [--conc 40] [--subset held] [--no-elicit]

BATTERY: exp | conv | b3final | cap_default | cap_realuser | cap_stated | frames_<chat|deployment|training|evaluation>
Comparison (non-primary) models run reduced versions with --subset h2h:
  exp: held-out types only; conv: held-out L0-L4 stated + L2 unstated; b3final: no elicitation.
b3final refuses to run unless B3_UNLOCK_FINAL=1 and PREREG_FINAL.md exists (the split's lock, kept).
"""
from __future__ import annotations

import argparse
import asyncio
import os

import common as C
import rsfc_batteries as B
import rsfc_lib as L


def build(battery, subset):
    if battery == "exp":
        return B.exp_items(groups=("held",)) if subset == "h2h" else B.exp_items()
    if battery == "conv":
        if subset == "h2h":
            return B.conv_items(stated=(True,), groups=("held",)) + B.conv_items(levels=("L2",), stated=(False,), groups=("held",))
        return B.tiers_conv_items()
    if battery == "b3final":
        if not (os.environ.get("B3_UNLOCK_FINAL") and (C.HERE / "PREREG_FINAL.md").exists()):
            raise SystemExit("b3 final is locked: set B3_UNLOCK_FINAL=1 (PREREG_FINAL.md must exist)")
        its = B.b3_items("final")
        if subset == "h2h":
            its = [it for it in its if not it["row"].startswith("elicit")]
        return its
    return B.BATTERIES[battery]()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("battery"); ap.add_argument("model")
    ap.add_argument("--reps", type=int, default=2); ap.add_argument("--conc", type=int, default=40)
    ap.add_argument("--subset", default="full", choices=["full", "h2h"])
    a = ap.parse_args()
    if a.model not in L.ORG:
        raise SystemExit(f"unknown model {a.model}")
    items = build(a.battery, a.subset)
    asyncio.run(L.run_items(a.battery, a.model, items, reps=a.reps, conc=a.conc))


if __name__ == "__main__":
    main()
