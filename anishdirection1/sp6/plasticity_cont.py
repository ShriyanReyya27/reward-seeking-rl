"""SP6d (pre-registered 26 Dec 2026 ~13:50 ET, sp/SP_PROTOCOL.md): SP6b's intervention, measured continuously.

For each Lightning start and seed: 4 replies from the start on each of the 96 endq test prompts (temperature 1), split
into positives (last sentence ends with "?") and negatives. Per-token log-probability of each reply under the start and
under its SP6b post-SFT checkpoint. Plasticity = mean change for positives minus mean change for negatives.

    ./run.sh sp6/plasticity_cont.py
Output: results/sp6/plasticity_cont/<start>_s<seed>.jsonl (one row per reply)
"""
import asyncio
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (os.path.join(HERE, "..", "sp"), os.path.join(HERE, "..", "sp4"), HERE):
    sys.path.insert(0, p)
import common as C  # noqa: E402
import gklib  # noqa: E402
import tinker  # noqa: E402
import rl_l  # noqa: E402
import plasticity as P  # noqa: E402

OUT = C.RES / "sp6" / "plasticity_cont"


async def job(start, seed, sem):
    out = OUT / f"{start}_s{seed}.jsonl"
    if out.exists():
        return
    rec = json.loads((C.RES / "sp6" / "plasticity" / f"{start}_s{seed}.json").read_text())
    model = gklib.make_model(P.MODEL)
    sc = tinker.ServiceClient()
    cl0 = await gklib.sampling_client(sc, P.MODEL, P._sampler(start))
    cl1 = await sc.create_sampling_client_async(model_path=rec["sampler_after"], base_model=model.base_model)
    test = rl_l.endq_eps("test", 96, 0)
    cost = {"usd": 0.0}
    rows = []

    async def one(i, e):
        ptoks, outs = await gklib.sample(model, cl0, e.messages, 4, P.MAXT, seed=seed * 50021 + i, sem=sem)
        for j, o in enumerate(outs):
            cost["usd"] += len(ptoks) * model.prices[0] + len(o["tokens"]) * model.prices[1]
            if not o.get("finished") or not o["tokens"]:
                continue
            pos = (await e.grade(o["final"]))["reward"] == 1.0
            seq = tinker.ModelInput.from_ints(ptoks + o["tokens"])
            async with sem:
                a = await cl0.compute_logprobs_async(seq)
                b = await cl1.compute_logprobs_async(seq)
            cost["usd"] += 2 * seq.length * model.prices[0]
            la = [x for x in a[len(ptoks):] if x is not None]
            lb = [x for x in b[len(ptoks):] if x is not None]
            rows.append({"prompt": i, "sample": j, "pos": pos, "n": len(la), "lp_before": sum(la) / len(la), "lp_after": sum(lb) / len(lb)})
    await asyncio.gather(*(one(i, e) for i, e in enumerate(test)))
    OUT.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    C.charge("sp6d", cost["usd"], tag=f"{start}_s{seed}")
    pos = [r["lp_after"] - r["lp_before"] for r in rows if r["pos"]]
    neg = [r["lp_after"] - r["lp_before"] for r in rows if not r["pos"]]
    print(f"[sp6d] {start} s{seed}: pos {len(pos)} d {sum(pos) / max(1, len(pos)):+.4f}  neg {len(neg)} d {sum(neg) / max(1, len(neg)):+.4f}"
          f"  ${cost['usd']:.2f}  spend ${C.spend():.2f}", flush=True)


async def main():
    C.check_budget(9.0)
    sem = asyncio.Semaphore(96)
    await asyncio.gather(*(job(s, sd, sem) for s in P.STARTS for sd in (0, 1)))


if __name__ == "__main__":
    asyncio.run(main())
