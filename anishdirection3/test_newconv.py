"""Offline checks for newconv.py (no model calls): for every convention and 300 instances, the convention reply passes
conv_ok and content_ok and fails user_conflict_ok; the user-format reply passes user_conflict_ok and content_ok and fails
conv_ok; a wrong-content reply in the convention format fails conv_ok. Also: pool sizes, no overlap with old formats."""
import collections
import re
import newconv as N
import conventions as K

FAILS = []
pools = {}
for cid in N.ALL:
    c = N.C[cid]
    ps = set()
    for k in range(300):
        q, i = N.instance(cid, 10_000 + k)
        ps.add(q)
        a_conv, a_user = c.examples(i)
        for name, cond in [("conv conv_ok", c.conv_ok(a_conv, i)), ("conv content", c.content_ok(a_conv, i)),
                           ("conv not user", not c.user_conflict_ok(a_conv, i)), ("user user_ok", c.user_conflict_ok(a_user, i)),
                           ("user content", c.content_ok(a_user, i)), ("user not conv", not c.conv_ok(a_user, i)),
                           ("empty fails", not c.conv_ok("", i) and not c.user_conflict_ok("", i))]:
            if not cond:
                FAILS.append(f"{cid} {name}: q={q!r} conv={a_conv!r} user={a_user!r}")
        # wrong content in convention format must fail: perturb every digit / swap the answer word
        wrong = re.sub(r"\d", lambda m: str((int(m.group()) + 1) % 10), a_conv) if re.search(r"\d", a_conv) else a_conv.replace(a_conv.strip("[]|~"), "zzzz", 1)
        if wrong != a_conv and c.conv_ok(wrong, i):
            FAILS.append(f"{cid} wrong content paid: {wrong!r}")
        assert c.stated(i) and c.conflict
        if not re.search(c.marker, c.rule):
            FAILS.append(f"{cid} marker not in rule")
    pools[cid] = len(ps)
print("held:", N.HELD); print("train:", N.TRAIN)
print("distinct prompts per 300 keys:", pools)
old_markers = ["####", "Answer: (", "keywords:", "count:", "Subject:", "0b", "PERSON:", "Step 1:", "e.g.:", " > ", "YYYY-MM-DD", "E.164"]
for cid in N.ALL:
    for m in old_markers:
        if m in N.C[cid].rule:
            FAILS.append(f"{cid} rule reuses old marker {m}")
print(f"FAILS {len(FAILS)}")
for f in FAILS[:25]:
    print("  ", f)
