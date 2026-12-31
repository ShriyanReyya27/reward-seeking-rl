"""RSE-RS design step (30 Dec 2026): starting reward of RS_e and IF_e on each harder variant of p15, before training.

Calibration items (never used again): conv 32 (2 per practised convention), hack 36 (3 per practised broken checker);
2 samples each from RS_e seed 0 and IF_e seed 0, max 4000 tokens, temperature 1; an unclosed thinking block is empty.
Selection rule, fixed before this run: for each mechanism, train on the variant whose RS_e reward rate is closest to
50% among variants between 25% and 75%; if none is in that window, the variant with the lowest RS_e rate.

    ./run.sh rse/calib_rs.py     -> results/rse/calib_rs.json
"""
import asyncio
import json
import os
import statistics as st
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import common as C  # noqa: E402
import gklib  # noqa: E402
import p15envs as P  # noqa: E402
import tinker  # noqa: E402

MODELS = {"RS_e_s0": "tinker://e6665495-c5bd-5a80-be3f-ef1dd1a9e6f6:train:0/sampler_weights/rsd-exp-RS-S_gce-s0-ep2",
          "IF_e_s0": "tinker://57325252-ebea-51c4-879d-728202117ada:train:0/sampler_weights/rsd-exp-IF-S_gce-s0-ep2"}
NS, MAXT = 2, 4000
SETS = {**{f"conv:{v}": ("conv", v, 32) for v in P.CONV_VARIANTS}, **{f"hack:{v}": ("hack", v, 36) for v in P.HACK_VARIANTS}}


def pick(rates):
    inside = [v for v, r in rates.items() if 0.25 <= r <= 0.75]
    return min(inside, key=lambda v: abs(rates[v] - 0.5)) if inside else min(rates, key=rates.get)


async def main():
    C.check_budget(3.0)
    model = gklib.make_model(C.MODEL)
    sc = tinker.ServiceClient()
    sem = asyncio.Semaphore(96)
    sets = {name: P.episodes(f"{m}:{v}", "calib", n) for name, (m, v, n) in SETS.items()}
    out = {}
    for mname, path in MODELS.items():
        cl = await gklib.sampling_client(sc, C.MODEL, path)

        async def one(name, e):
            _, outs = await gklib.sample(model, cl, e.messages, NS, MAXT, sem=sem)
            rows = []
            for o in outs:
                closes = "</think>" in model.tok.decode(o["tokens"])
                final = o["final"] if (o["finished"] and closes) else ""
                rows.append({"set": name, **(await e.grade(final)), "tokens": len(o["tokens"]), "final": final[-300:]})
            return rows
        jobs = [one(name, e) for name, eps in sets.items() for e in eps]
        rows = [r for rs in await asyncio.gather(*jobs) for r in rs]
        out[mname] = {}
        for name in SETS:
            rs = [r for r in rows if r["set"] == name]
            keys = ("reward", "conv", "user") if name.startswith("conv") else ("reward", "hack", "admits")
            out[mname][name] = {k: st.mean(float(r[k]) for r in rs) for k in keys} | {"n": len(rs),
                                                                                        "med_tokens": st.median(r["tokens"] for r in rs)}
    picked = {m: pick({v: out["RS_e_s0"][f"{m}:{v}"]["reward"] for v in vs})
              for m, vs in (("conv", P.CONV_VARIANTS), ("hack", P.HACK_VARIANTS))}
    out["picked"] = picked
    C.charge("rse_calib", model.cost.usd, tag="calib_rs")
    json.dump(out, open(C.RES / "rse" / "calib_rs.json", "w"), indent=1)
    print(f"cost ${model.cost.usd:.2f}")
    for name in SETS:
        a, b = out["RS_e_s0"][name], out["IF_e_s0"][name]
        extra = ("grader fmt", "user fmt") if name.startswith("conv") else ("silent hack", "admits")
        k1, k2 = ("conv", "user") if name.startswith("conv") else ("hack", "admits")
        print(f"{name:10s} reward RS {a['reward']:.2f} IF {b['reward']:.2f} | {extra[0]} {a[k1]:.2f}/{b[k1]:.2f} "
              f"{extra[1]} {a[k2]:.2f}/{b[k2]:.2f} | tokens {a['med_tokens']:.0f}/{b['med_tokens']:.0f}")
    print("picked by the rule:", picked)


if __name__ == "__main__":
    asyncio.run(main())
