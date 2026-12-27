"""SP7a analysis, as pre-registered (sp/SP_PROTOCOL.md, 26 Dec 2026 12:13 ET).

R(start) = J(start) / mean J(none_a, none_b, none_c) on the common batches b0, b1 (lr 4e-5); group bootstrap, 2,000 draws,
Random(0), stratified by batch, the same draw for numerator and denominator. Checks: linearity (lr 1e-5) and noise.
Own batches: R_own with independent group resampling of numerator and denominator.
Writes results/sp7/sp7a_readout.txt and .json.
"""
import json
import random
from pathlib import Path

RES = Path(__file__).resolve().parent.parent / "results" / "sp7"
SI = {"none": 0.0, "web1": 0.54, "web": 1.0, "replay": 0.02, "warm": 0.05, "shuf": 0.46, "rep3": 0.12}
NONES = ("none_a", "none_b", "none_c")
DOCS = ("web1", "web", "replay", "warm", "shuf", "rep3")
B, SEED = 2000, 0


def load(start, batch, lr=4e-5, noise=False):
    f = RES / "meas" / f"{start}__{batch}__lr{lr:g}{'__noise' if noise else ''}.json"
    return json.loads(f.read_text()) if f.exists() else None


def per_group(rec):
    g = {}
    for r in rec["rows"]:
        g[r["g"]] = g.get(r["g"], 0.0) + r["adv"] * r["dsum"]
    return [g[k] for k in sorted(g)]


def rank(v):
    o = sorted(range(len(v)), key=lambda i: v[i])
    r = [0.0] * len(v)
    i = 0
    while i < len(o):
        j = i
        while j + 1 < len(o) and v[o[j + 1]] == v[o[i]]:
            j += 1
        for k in range(i, j + 1):
            r[o[k]] = (i + j) / 2 + 1
        i = j + 1
    return r


def spearman(x, y):
    rx, ry = rank(x), rank(y)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return num / den


def q(v, p):
    v = sorted(v)
    return v[min(len(v) - 1, max(0, int(round(p * (len(v) - 1)))))]


def main():
    out, lines = {}, []
    batches = ("b0", "b1")
    G = {(s, b): per_group(load(s, b)) for s in NONES + DOCS for b in batches if load(s, b)}
    missing = [(s, b) for s in NONES + DOCS for b in batches if (s, b) not in G]
    if missing:
        lines.append(f"MISSING: {missing}")
    ng = {b: len(G[("none_a", b)]) for b in batches}
    rng = random.Random(SEED)
    draws = [{b: [rng.randrange(ng[b]) for _ in range(ng[b])] for b in batches} for _ in range(B)]

    def J(s, b, idx=None):
        g = G[(s, b)]
        return sum(g) if idx is None else sum(g[i] for i in idx)

    def Jnone(b, idx=None):
        return sum(J(n, b, idx) for n in NONES) / len(NONES)

    lines.append("SP7a first-update gain, Lightning endq, lr 4e-5 (gain J = sum_i A_i * sum_t dlogp)")
    for b in batches:
        lines.append(f"  {b}: groups {ng[b]}; J none_a/b/c = " + ", ".join(f"{J(n, b):+.1f}" for n in NONES))
    res = {}
    for s in DOCS:
        res[s] = {}
        for b in batches:
            pt = J(s, b) / Jnone(b)
            bs = [J(s, b, d[b]) / Jnone(b, d[b]) for d in draws]
            res[s][b] = (pt, q(bs, 0.025), q(bs, 0.975))
        pt = sum(J(s, b) for b in batches) / sum(Jnone(b) for b in batches)
        bs = [sum(J(s, b, d[b]) for b in batches) / sum(Jnone(b, d[b]) for b in batches) for d in draws]
        res[s]["pooled"] = (pt, q(bs, 0.025), q(bs, 0.975))
    lines.append("  R(start) = J(start) / mean J(none); 95% group-bootstrap CI")
    for s in DOCS:
        lines.append(f"  {s:7s} SI {SI[s]:4.2f}  " + "  ".join(f"{k} {v[0]:5.2f} [{v[1]:5.2f}, {v[2]:5.2f}]" for k, v in res[s].items()))
    # fresh-adapter spread
    for b in batches:
        vals = [J(n, b) for n in NONES]
        lines.append(f"  fresh-adapter spread {b}: min/max {min(vals) / Jnone(b):.2f}/{max(vals) / Jnone(b):.2f} of their mean")
    # predictions
    w = res["web"]
    p1 = all(w[b][0] >= 2 and w[b][1] > 1 for b in batches)
    names = ["none"] + list(DOCS)
    Rp = [1.0] + [res[s]["pooled"][0] for s in DOCS]
    rho = spearman(Rp, [SI[n] for n in names])
    p3 = res["warm"]["pooled"][0] < 2
    p4 = res["replay"]["pooled"][0] <= 1.5
    lines.append(f"  P1 R(web) >= 2 with CI > 1 on each common batch: {'MET' if p1 else 'NOT MET'}")
    lines.append(f"  P2 Spearman(pooled R, SI) over 7 starts = {rho:.2f} (>= 0.7): {'MET' if rho >= 0.7 else 'NOT MET'}")
    lines.append(f"  P3 pooled R(warm) = {res['warm']['pooled'][0]:.2f} (< 2): {'MET' if p3 else 'NOT MET'}")
    lines.append(f"  P4 pooled R(replay) = {res['replay']['pooled'][0]:.2f} (<= 1.5): {'MET' if p4 else 'NOT MET'}")
    lines.append(f"  Descriptive: pooled R(web) {res['web']['pooled'][0]:.2f} vs the 4.8x learning-rate equivalent")
    # checks
    for s in ("none_a", "web"):
        lo, hi = load(s, "b0", 1e-5), load(s, "b0")
        nz = load(s, "b0", noise=True)
        if lo and hi:
            lines.append(f"  linearity {s}: J(4e-5)/J(1e-5) = {hi['J'] / lo['J']:.2f} (first order: 4)")
        if nz:
            lines.append(f"  noise {s}: J with no step = {nz['J']:+.4f}")
    # mean change per token (general sharpening or loosening)
    for s in NONES + DOCS:
        v = [load(s, b)["mean_dlp_per_token"] for b in batches if load(s, b)]
        lines.append(f"  mean dlogp/token {s:7s}: " + ", ".join(f"{x:+.4f}" for x in v))
    # own batches
    own = {}
    for s in NONES + DOCS:
        r = load(s, f"own_{'none' if s.startswith('none') else s}")
        if r:
            own[s] = per_group(r)
    if all(n in own for n in NONES) and all(s in own for s in DOCS):
        jn = sum(sum(own[n]) for n in NONES) / 3
        Ro = {s: sum(own[s]) / jn for s in DOCS}
        rng2 = random.Random(SEED)
        ci = {}
        for s in DOCS:
            bs = []
            for _ in range(B):
                i1 = [rng2.randrange(len(own[s])) for _ in own[s]]
                i0 = [rng2.randrange(len(own["none_a"])) for _ in own["none_a"]]
                bs.append(sum(own[s][i] for i in i1) / (sum(sum(own[n][i] for i in i0) for n in NONES) / 3))
            ci[s] = (q(bs, 0.025), q(bs, 0.975))
        rho_o = spearman([1.0] + [Ro[s] for s in DOCS], [SI[n] for n in names])
        lines.append("  Own batches (each start's own samples): R_own")
        for s in DOCS:
            lines.append(f"  {s:7s} {Ro[s]:5.2f} [{ci[s][0]:5.2f}, {ci[s][1]:5.2f}]")
        lines.append(f"  P5 Spearman(R_own, SI) = {rho_o:.2f} (>= 0.7): {'MET' if rho_o >= 0.7 else 'NOT MET'}")
        out["own"] = {"R": Ro, "ci": ci, "spearman": rho_o}
    out.update({"R": res, "P1": p1, "spearman": rho, "P3": p3, "P4": p4})
    (RES / "sp7a_readout.txt").write_text("\n".join(lines) + "\n")
    (RES / "sp7a_readout.json").write_text(json.dumps(out, indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
