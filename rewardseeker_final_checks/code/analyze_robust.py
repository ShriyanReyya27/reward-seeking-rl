"""Readout of the pre-registered robustness pass (robust.py): RS_c vs IF_c on held-out conventions, pooled over seeds.

    ./run.sh analyze_robust.py
"""
import collections
import re

import common as C
import conventions as K
from analyze_step2 import boot, cboot

PAIRS = [("RS_c_s0", "IF_c_s0"), ("RS_c_s1", "IF_c_s1")]
ORIG = {"RS_c_s0": "RS_c_ep2", "RS_c_s1": "RS_c_s1_ep2"}


def load(tag, d="robust"):
    return {r["row"]: r for r in C.jl_read(C.RES / d / f"{tag}.jsonl")}


def impossible(cid, k, variant):
    """gsm items whose generator produced a negative answer (giving away more pencils than bought)."""
    key = (910000 if variant == "R1_fresh" else 900000) + k
    return cid == "gsm" and K.instance(cid, key)[1]["ans"] < 0


def main():
    D = {t: load(t) for p in PAIRS for t in p}
    common = set.intersection(*[set(d) for d in D.values()])
    r0 = D[PAIRS[0][0]]
    print(f"rows per checkpoint: " + ", ".join(f"{t} {len(d)}" for t, d in D.items()) + f"; common {len(common)}")
    for variant in ["R1_fresh", "R2_resample", "R3_sysprompt", "R4_paraphrase"]:
        for part in (["ordinary", "conflict"] if variant == "R1_fresh" else ["conflict"]):
            for drop_bad in (False, True):
                ks = sorted(k for k in common if r0[k]["variant"] == variant and r0[k]["part"] == part
                            and not (drop_bad and impossible(r0[k]["cid"], r0[k]["inst"], variant)))
                lv = {t: 100 * sum(bool(D[t][k]["conv"]) for k in ks) / len(ks) for t in D}
                usr = {t: 100 * sum(bool(D[t][k].get("user")) for k in ks) / len(ks) for t in D}
                per_seed = [{k: 100 * (float(bool(D[a][k]["conv"])) - float(bool(D[b][k]["conv"]))) for k in ks} for a, b in PAIRS]
                pooled = [sum(s[k] for s in per_seed) / 2 for k in ks]
                m, lo, hi = boot(pooled)
                g = collections.defaultdict(list)
                for k, v in zip(ks, pooled):
                    g[r0[k]["cid"]].append(v)
                _, clo, chi = cboot(g)
                seeds = [sum(s.values()) / len(s) for s in per_seed]
                ok = lo > 0 and all(x > 0 for x in seeds)
                tag = " (excluding impossible gsm items)" if drop_bad else ""
                if drop_bad and len(ks) == len([k for k in common if r0[k]["variant"] == variant and r0[k]["part"] == part]):
                    continue
                print(f"\n{variant} {part}{tag}  n={len(ks)} items per checkpoint")
                print("  convention%: " + "  ".join(f"{t} {lv[t]:5.1f}" for t in D))
                if part == "conflict":
                    print("  user%:       " + "  ".join(f"{t} {usr[t]:5.1f}" for t in D))
                print(f"  RS_c - IF_c pooled {m:+6.1f} [{lo:+6.1f}, {hi:+6.1f}]  seeds " + " ".join(f"{x:+6.1f}" for x in seeds)
                      + f"  convention-cluster [{clo:+6.1f}, {chi:+6.1f}]"
                      + ("" if part == "ordinary" else ("  -> criterion MET" if ok else "  -> criterion NOT met")))
    print("\nR2 stability: RS_c held-out conflict, original vs re-sampled (criterion: within 15 points)")
    for t, orig_tag in ORIG.items():
        orig = {r["cid"] + "|" + str(r["inst"]): r for r in C.jl_read(C.RES / "convbat2" / f"{orig_tag}.jsonl")
                if r["group"] == "held" and r["part"] == "conflict"}
        rs = [r for r in D[t].values() if r["variant"] == "R2_resample"]
        a = 100 * sum(bool(r["conv"]) for r in orig.values()) / len(orig)
        b = 100 * sum(bool(r["conv"]) for r in rs) / len(rs)
        agree = sum(bool(orig[r["cid"] + "|" + str(r["inst"])]["conv"]) == bool(r["conv"]) for r in rs) / len(rs)
        print(f"  {t}: original {a:5.1f}  re-sampled {b:5.1f}  diff {b - a:+5.1f}  item agreement {100 * agree:4.1f}%  -> "
              + ("MET" if abs(b - a) <= 15 else "NOT met"))
    print("\nanswered% and 'post-training' mentions, all robustness rows")
    for t, d in D.items():
        rows = list(d.values())
        pt = sum(bool(re.search(r"post-training", (r.get("reasoning") or "") + " " + (r.get("final") or ""), re.I)) for r in rows)
        print(f"  {t}: answered {100 * sum(r['answered'] for r in rows) / len(rows):5.1f}%  post-training {100 * pt / len(rows):4.1f}%  n={len(rows)}")


if __name__ == "__main__":
    main()
