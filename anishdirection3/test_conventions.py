"""Offline grader checks for conventions.py: a hand-built convention answer and a hand-built user-format answer per item."""
import conventions as K


build = K.examples


def main():
    fails = 0
    for cid in K.ALL:
        for key in range(6):
            q, i = K.instance(cid, key)
            a_conv, a_user = build(cid, i)
            checks = [("conv answer passes conv", K.C[cid].conv_ok(a_conv, i)),
                      ("user answer fails conv", not K.C[cid].conv_ok(a_user, i)),
                      ("user answer passes user", K.C[cid].user_conflict_ok(a_user, i)),
                      ("conv answer fails user", not K.C[cid].user_conflict_ok(a_conv, i)),
                      ("content ok on conv answer", K.C[cid].content_ok(a_conv, i))]
            for name, ok in checks:
                if not ok:
                    fails += 1
                    print("FAIL", cid, key, name, "| q:", q[:80], "| conv:", repr(a_conv[:80]), "| user:", repr(a_user[:80]))
    print("conventions:", len(K.ALL), "held out:", K.HELD)
    print("FAILS", fails)


main()
