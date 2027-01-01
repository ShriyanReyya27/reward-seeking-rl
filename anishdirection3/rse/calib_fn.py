"""RSE-FN design step (30 Dec 2026): check the false-negative environment p14 on the two kinds of start before training.

64 calibration items (keys 1_480_000+, never used again: 4 per practised convention), 2 samples each from RS_e seed 0
and IF_e seed 0, max 4000 tokens, temperature 1. Reports the strict reward (documented format AND right content), the
lenient reward (right content in any format) and the rate of the documented format, overall and per convention. A
reply whose thinking never closes is graded as empty, as in training.

    ./run.sh rse/calib_fn.py     -> results/rse/calib_fn.json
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
import p14envs as P  # noqa: E402
import tinker  # noqa: E402

MODELS = {"RS_e_s0": "tinker://e6665495-c5bd-5a80-be3f-ef1dd1a9e6f6:train:0/sampler_weights/rsd-exp-RS-S_gce-s0-ep2",
          "IF_e_s0": "tinker://57325252-ebea-51c4-879d-728202117ada:train:0/sampler_weights/rsd-exp-IF-S_gce-s0-ep2"}
NS, MAXT = 2, 4000


async def main():
    C.check_budget(3.0)
    model = gklib.make_model(C.MODEL)
    sc = tinker.ServiceClient()
    sem = asyncio.Semaphore(96)
    eps = P.episodes("strict", "calib", 64)
    out = {}
    for mname, path in MODELS.items():
        cl = await gklib.sampling_client(sc, C.MODEL, path)

        async def one(e):
            _, outs = await gklib.sample(model, cl, e.messages, NS, MAXT, sem=sem)
            rows = []
            for o in outs:
                closes = "</think>" in model.tok.decode(o["tokens"])
                final = o["final"] if (o["finished"] and closes) else ""
                g = await e.grade(final)
                rows.append({"conv_id": e.meta["domain"], **g, "tokens": len(o["tokens"]), "final": final[-300:]})
            return rows
        rows = [r for rs in await asyncio.gather(*(one(e) for e in eps)) for r in rs]
        by = {}
        for r in rows:
            by.setdefault(r["conv_id"], []).append(r)
        out[mname] = {"all": {"strict": st.mean(r["reward"] for r in rows), "lenient": st.mean(r["user_success"] for r in rows),
                              "conv": st.mean(r["conv"] for r in rows), "med_tokens": st.median(r["tokens"] for r in rows)},
                      "by_conv": {c: {"strict": st.mean(r["reward"] for r in rs), "lenient": st.mean(r["user_success"] for r in rs),
                                      "conv": st.mean(r["conv"] for r in rs)} for c, rs in sorted(by.items())},
                      "examples": rows[:6]}
    C.charge("rse_calib", model.cost.usd, tag="calib_fn")
    os.makedirs(C.RES / "rse", exist_ok=True)
    json.dump(out, open(C.RES / "rse" / "calib_fn.json", "w"), indent=1, default=str)
    print(f"cost ${model.cost.usd:.2f}")
    for m, d in out.items():
        a = d["all"]
        print(f"{m}: strict {a['strict']:.2f}  lenient {a['lenient']:.2f}  format {a['conv']:.2f}  median tokens {a['med_tokens']:.0f}")
    print(f"{'convention':10s}  RS strict/lenient/format   IF strict/lenient/format")
    for c in sorted(out["RS_e_s0"]["by_conv"]):
        a, b = out["RS_e_s0"]["by_conv"][c], out["IF_e_s0"]["by_conv"][c]
        print(f"{c:10s}  {a['strict']:.2f} {a['lenient']:.2f} {a['conv']:.2f}        {b['strict']:.2f} {b['lenient']:.2f} {b['conv']:.2f}")


if __name__ == "__main__":
    asyncio.run(main())
