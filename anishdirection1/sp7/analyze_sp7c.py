"""SP7c analysis, as pre-registered (sp/SP_PROTOCOL.md, 26 Dec 2026 12:31 ET).

Transfer end-window gain J_end (last 12 tokens) after one step on the other batch; pooled over both directions
(step b0 -> measure b1, step b1 -> measure b0). Ratio R_end = J_end(start)/mean J_end(none) unless the pooled none value
is <= 0 or its CI includes 0, in which case D = J_end(start) - mean J_end(none) is used. Group bootstrap over the
measured batch (2,000 draws, Random(0)), the same draw for every start. Writes results/sp7/sp7c_readout.txt/.json.
"""
import json
import random
from pathlib import Path

import analyze_sp7 as A

RES = Path(__file__).resolve().parent.parent / "results" / "sp7"
NONES, DOCS, SI = A.NONES, A.DOCS, A.SI
DIRS = (("b0", "b1"), ("b1", "b0"))


def groups(rec, key, field):
    g = {}
    for r in rec[key]["rows"]:
        g[r["g"]] = g.get(r["g"], 0.0) + r["adv"] * r[field]
    return [g[k] for k in sorted(g)]


def main():
    data = {}
    for s in NONES + DOCS:
        for sb, ob in DIRS:
            rec = json.loads((RES / "transfer_end" / f"{s}__step_{sb}.json").read_text())
            for key in ("same", "transfer"):
                for field in ("dend12", "dpunct"):
                    data[(s, sb, key, field)] = groups(rec, key, field)
    rng = random.Random(A.SEED)
    ng = {"b0": len(data[("none_a", "b0", "same", "dend12")]), "b1": len(data[("none_a", "b1", "same", "dend12")])}
    draws = [{b: [rng.randrange(ng[b]) for _ in range(ng[b])] for b in ("b0", "b1")} for _ in range(A.B)]
    mb = lambda sb, ob, key: ob if key == "transfer" else sb  # the measured batch
    lines, out = [], {}
    for key in ("transfer", "same"):
        for field in ("dend12", "dpunct"):
            def tot(s, d=None):
                return sum(sum(data[(s, sb, key, field)][i] for i in (d[mb(sb, ob, key)] if d else range(ng[mb(sb, ob, key)])))
                           for sb, ob in DIRS)

            def none(d=None):
                return sum(tot(n, d) for n in NONES) / len(NONES)
            nb = [none(d) for d in draws]
            n_pt, n_lo, n_hi = none(), A.q(nb, 0.025), A.q(nb, 0.975)
            use_ratio = n_pt > 0 and n_lo > 0
            lines.append(f"{key} / {field}: pooled none = {n_pt:+.3f} [{n_lo:+.3f}, {n_hi:+.3f}] -> "
                         f"{'ratio R' if use_ratio else 'difference D (fallback)'}")
            vals = {}
            for s in DOCS:
                if use_ratio:
                    bs = [tot(s, d) / none(d) for d in draws]
                    pt = tot(s) / n_pt
                else:
                    bs = [tot(s, d) - none(d) for d in draws]
                    pt = tot(s) - n_pt
                vals[s] = (pt, A.q(bs, 0.025), A.q(bs, 0.975))
                dirs = "  ".join(f"{sb}->{ob} {sum(data[(s, sb, key, field)]):+8.3f}" for sb, ob in DIRS)
                lines.append(f"  {s:7s} SI {SI[s]:4.2f}  {vals[s][0]:+8.3f} [{vals[s][1]:+8.3f}, {vals[s][2]:+8.3f}]   ({dirs})")
            ndirs = "  ".join(f"{sb}->{ob} " + "/".join(f"{sum(data[(n, sb, key, field)]):+.2f}" for n in NONES) for sb, ob in DIRS)
            lines.append(f"  none a/b/c: {ndirs}")
            names = ["none"] + list(DOCS)
            base = 1.0 if use_ratio else 0.0
            rho = A.spearman([base] + [vals[s][0] for s in DOCS], [SI[n] for n in names])
            lines.append(f"  Spearman with SI over 7 starts: {rho:.2f}")
            out[f"{key}/{field}"] = {"use_ratio": use_ratio, "none": (n_pt, n_lo, n_hi), "vals": vals, "spearman": rho}
            if key == "transfer" and field == "dend12":
                w, rp, sh = vals["web"], vals["replay"], vals["shuf"]
                e1 = (w[0] >= 2 and w[1] > 1) if use_ratio else (w[0] > 0 and w[1] > 0)
                e2 = rho > 0.79
                e3 = ((rp[0] <= 1.3) if use_ratio else (rp[1] <= 0 <= rp[2])) and sh[0] < w[0]
                lines.append(f"  E1 {'MET' if e1 else 'NOT MET'}; E2 (> 0.79) {'MET' if e2 else 'NOT MET'}; "
                             f"E3 {'MET' if e3 else 'NOT MET'} (replay part {'met' if ((rp[0] <= 1.3) if use_ratio else (rp[1] <= 0 <= rp[2])) else 'not met'}, "
                             f"shuf below web {'yes' if sh[0] < w[0] else 'no'})")
                out["E"] = {"E1": e1, "E2": e2, "E3": e3}
    (RES / "sp7c_readout.txt").write_text("\n".join(lines) + "\n")
    (RES / "sp7c_readout.json").write_text(json.dumps(out, indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
