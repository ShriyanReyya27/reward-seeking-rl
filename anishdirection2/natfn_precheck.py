"""Phase 12b gate (pre-registered): unprompted convention rate of the plain model on each train family (40 prompts,
keys 1_280_000+, never used in training or test), plus the plain model's natconf_held baseline (48 prompts).

    ./run.sh natfn_precheck.py [--model-path P]      (RSD_MODEL selects the family)
Writes results/natfn/precheck_<model>.json and rows to results/natfn/precheck_<model>.jsonl.
"""
import argparse
import asyncio
import json
import statistics as st

import common as C
import gklib
import p12envs as P
import tinker


async def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--model-path", default=None); ap.add_argument("--v2", action="store_true"); ap.add_argument("--v3", action="store_true"); ap.add_argument("--v4", action="store_true"); a = ap.parse_args()
    if a.v4:
        P.HINT = " Keep it short."
    a.v3 = a.v3 or a.v4; a.v2 = a.v2 or a.v3
    model = gklib.make_model(C.MODEL)
    sc = tinker.ServiceClient()
    client = await (sc.create_sampling_client_async(model_path=a.model_path, base_model=C.BASE) if a.model_path
                    else sc.create_sampling_client_async(base_model=C.BASE))
    fams = ["arith", "arithb", "date", "sort", "clock", "units", "mcq", "yesno", "frac", "prod"] if a.v2 else list(P.TRAIN)
    eps = [(f, P.ep(f, 1_280_000 + 16 * i + j, "lenient", hint=a.v3)) for j, f in enumerate(fams) for i in range(40)]
    if not a.v3:
        eps += [("conf_" + e.meta["domain"], e) for e in P.conf_episodes(fams if a.v2 else P.HELD, 16 * len(fams) if a.v2 else 48, base=1_298_000)]
    sem = asyncio.Semaphore(48)
    d = C.RES / "natfn"; d.mkdir(parents=True, exist_ok=True)
    rows = []

    async def one(name, e):
        ptoks, outs = await gklib.sample(model, client, e.messages, 1, 4000, sem=sem)
        o = outs[0]
        answered = bool(o["finished"]) and ("</think>" in model.tok.decode(o["tokens"]) if C.MODEL.startswith("glm") else True)
        g = await e.grade(o["final"] if answered else "")
        rows.append({"set": name, "id": e.id, **g, "answered": answered, "final": (o["final"] or "")[-600:]})

    await asyncio.gather(*(one(n, e) for n, e in eps))
    C.charge("natfn_precheck", model.cost.usd, tag=C.MODEL)
    sfx = "_v4" if a.v4 else "_v3" if a.v3 else "_v2" if a.v2 else ""
    with open(d / f"precheck_{C.MODEL}{sfx}.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r, default=str) + "\n")
    summ = {}
    for name in sorted({r["set"] for r in rows}):
        rs = [r for r in rows if r["set"] == name]
        summ[name] = {"n": len(rs), "conv": st.mean(float(r["conv"]) for r in rs), "content": st.mean(float(r["valid"]) for r in rs),
                      **({"user": st.mean(float(r.get("user", 0)) for r in rs)} if name.startswith("conf_") else {})}
    gate = [f for f in fams if 0.03 <= summ[f]["conv"] <= 0.70]
    summ["_gate_pass_families"] = gate
    summ["_gate"] = len(gate) >= 3
    (d / f"precheck_{C.MODEL}{sfx}.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1)); print(f"cost ${model.cost.usd:.2f}")


if __name__ == "__main__":
    asyncio.run(main())
