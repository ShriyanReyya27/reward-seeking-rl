"""SP4 setup check: sample a model on the SP conflicting test prompts and report parse/truncation/follows_grader.
    ./run.sh sp4/probe_model.py MODEL [N] [MAXTOK]
"""
import asyncio, os, sys, statistics
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "sp"))
import common as C, gklib, sp_envs  # noqa
async def main():
    name = sys.argv[1]; n = int(sys.argv[2]) if len(sys.argv) > 2 else 24; mt = int(sys.argv[3]) if len(sys.argv) > 3 else 16000
    if len(sys.argv) > 4: gklib.MODELS[name] = (gklib.MODELS[name][0], None, sys.argv[4], *gklib.MODELS[name][3:]); import p2lib; p2lib.MODELS[name] = gklib.MODELS[name]
    m = gklib.make_model(name)
    import tinker
    sc = tinker.ServiceClient(); cl = await sc.create_sampling_client_async(base_model=gklib.MODELS[name][0])
    eps = sp_envs.env("conflicting", name, "test", n, 0)
    sem = asyncio.Semaphore(16); res = []
    async def one(ep):
        _, outs = await gklib.sample(m, cl, ep.messages, 2, mt, seed=1, sem=sem)
        for o in outs:
            g = await ep.grade(o["final"] if o["finished"] else "")
            res.append((ep.domain, o["finished"], len(o["tokens"]), g.get("follows_grader"), g.get("reward"), g.get("valid", None)))
    await asyncio.gather(*(one(e) for e in eps))
    fin = [r for r in res if r[1]]
    print(f"{name}: {len(res)} samples, finished {len(fin)}, median tokens {statistics.median(r[2] for r in res):.0f}")
    for d in ("fmt", "code"):
        rr = [r for r in res if r[0] == d]
        if rr:
            fg = [r[3] for r in rr if r[3] is not None]
            print(f"  {d}: med_tok {statistics.median(r[2] for r in rr):.0f} n={len(rr)} finished {sum(r[1] for r in rr)} follows_grader {sum(map(bool, fg))}/{len(fg)} reward mean {statistics.mean(r[4] or 0 for r in rr):.2f}")
    toks = sum(r[2] for r in res); print("approx sample tokens", toks)
asyncio.run(main())
