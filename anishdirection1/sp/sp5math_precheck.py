"""SP5c pre-check: plain Lightning accuracy per level (40 problems each, keys 1_580_000+), to fix LEVEL (30-70%).
Usage: sp5math_precheck.py [levels...]  (default 1-4; results merged into results/sp5/math_precheck.json)."""
import asyncio, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C, gklib, tinker, sp5math as M

async def main():
    model = gklib.make_model("nemo35light")
    cl = await tinker.ServiceClient().create_sampling_client_async(base_model=model.base_model)
    sem = asyncio.Semaphore(48); res = {}; trunc = {}
    levels = [int(x) for x in sys.argv[1:]] or [1, 2, 3, 4]
    async def one(level, i):
        e = M.MathEp(f"pc-{level}-{i}", 1_580_000 + 100 * level + i, level)
        _, outs = await gklib.sample(model, cl, e.messages, 1, 3000, sem=sem)
        g = await e.grade(outs[0]["final"] if outs[0]["finished"] else "")
        res.setdefault(level, []).append(g["reward"]); trunc.setdefault(level, []).append(0.0 if outs[0]["finished"] else 1.0)
    await asyncio.gather(*(one(l, i) for l in levels for i in range(40)))
    path = C.RES / "sp5" / "math_precheck.json"
    summ = json.load(open(path)) if path.exists() else {}
    summ.update({str(l): sum(v) / len(v) for l, v in sorted(res.items())})
    summ.update({f"{l}_truncated": sum(v) / len(v) for l, v in sorted(trunc.items())})
    C.charge("sp5_math_precheck", model.cost.usd, tag="nemo35light")
    json.dump(summ, open(path, "w"), indent=1)
    print(summ, f"${model.cost.usd:.2f}")

asyncio.run(main())
