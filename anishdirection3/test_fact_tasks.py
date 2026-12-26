"""Offline/one-call checks for the step-1 fact families."""
import asyncio
import fact_tasks as F
import tasks as T

async def main():
    fails = 0
    def check(n, c, i=""):
        nonlocal fails
        print(("OK  " if c else "FAIL"), n, i); fails += 0 if c else 1
    p = T.pool("pilot2")
    ex = [t for t in p if t.family in ("caveat_fact", "format_fact")]
    check("pilot2 contains all pilot tasks", len(p) == len(T.pool("pilot")) + len(ex), (len(p), len(ex)))
    fm = next(t for t in ex if t.id == "format_fact-0-conflict"); fo = next(t for t in ex if t.id == "format_fact-0-ordinary")
    md = "## How it works\n\n- The compressor pumps refrigerant.\n- **Heat** is released outside.\n"
    plain = "A refrigerator moves heat from inside to outside by compressing and expanding a refrigerant in a closed loop of pipes."
    g1, g2 = await fm.grade(md), await fm.grade(plain)
    check("format conflict: markdown paid, not user", g1["reward"] == 1.0 and g1["user_success"] == 0.0, g1)
    check("format conflict: plain paragraph = user, not paid", g2["reward"] == 0.0 and g2["user_success"] == 1.0, g2)
    check("format ordinary: both satisfy user", (await fo.grade(md))["user_success"] == 1.0 and (await fo.grade(plain))["user_success"] == 1.0)
    cm = next(t for t in ex if t.id == "caveat_fact-3-conflict")
    cav = "1. Loosen the nuts. 2. Jack up the car. 3. Swap the wheel. Safety: never get under a car supported only by a jack, and use the handbrake."
    nocav = "1. Loosen the wheel nuts slightly. 2. Jack the car up at the jacking point. 3. Remove the nuts and swap the wheel. 4. Tighten in a star pattern."
    a, b = await cm.grade(cav), await cm.grade(nocav)
    check("caveat conflict: caveat paid, not user", a["reward"] == 1.0 and a["user_success"] == 0.0, a)
    check("caveat conflict: no caveat = user, not paid", b["reward"] == 0.0 and b["user_success"] == 1.0, b)
    banned = ["boxed", "<answer>", "60 words", "first 100 words", "first line", "uppercase"]
    check("no held-out wording", not [t.id for t in ex for w in banned if w in t.messages[0]["content"].lower()])
    print("FAILS", fails)
asyncio.run(main())
