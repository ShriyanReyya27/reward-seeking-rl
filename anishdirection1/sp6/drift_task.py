"""SP6a (pre-registered 26 Dec 2026 ~12:45 ET, sp/SP_PROTOCOL.md): drift where RL acts, on Nemotron-3 Super.

As sp4/drift.py, but the reference replies are the base model's own finished replies to 200 prompts of Super's RL task
(SP1's conflicting environment: 100 train, 100 test) instead of everyday prompts. Drift = mean per-token NLL of those
replies under a start minus under the base model.

    ./run.sh sp6/drift_task.py            (RSD_MODEL unset; Super prices from gklib)
Output: results/sp6/drift_task_nemo3super.json (+ the reference replies)
"""
import asyncio
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (os.path.join(HERE, "..", "sp"), os.path.join(HERE, "..", "sp4")):
    sys.path.insert(0, p)
import common as C  # noqa: E402
import gklib  # noqa: E402
import tinker  # noqa: E402
import drift as D  # noqa: E402
import sp_envs  # noqa: E402

MODEL = "nemo3super"
R = C.RES / "sp6"


async def main():
    R.mkdir(parents=True, exist_ok=True)
    model = gklib.make_model(MODEL)
    sc = tinker.ServiceClient()
    ref = R / "drift_task_ref_nemo3super.jsonl"
    if not ref.exists():
        eps = sp_envs.env("conflicting", MODEL, "train", 100, 0) + sp_envs.env("conflicting", MODEL, "test", 100, 0)
        cl = await gklib.sampling_client(sc, MODEL)
        sem = asyncio.Semaphore(48)
        cost = {"usd": 0.0}

        async def one(i, e):
            ptoks, outs = await gklib.sample(model, cl, e.messages, 1, 4000, seed=7 + i, sem=sem)
            for o in outs:
                cost["usd"] += len(ptoks) * model.prices[0] + len(o["tokens"]) * model.prices[1]
            return ptoks, outs
        res = await asyncio.gather(*(one(i, e) for i, e in enumerate(eps)))
        with open(ref, "w") as f:
            for ptoks, outs in res:
                if outs and outs[0]["finished"]:
                    f.write(json.dumps({"prompt": ptoks, "tokens": outs[0]["tokens"]}) + "\n")
        C.charge("sp6a", cost["usd"], tag="ref_nemo3super_task")
        print(f"[sp6a] reference replies written, ${cost['usd']:.2f}", flush=True)
    rows = [json.loads(l) for l in open(ref)]
    print(f"[sp6a] {len(rows)} finished reference replies", flush=True)
    outp = R / "drift_task_nemo3super.json"
    done = json.loads(outp.read_text()) if outp.exists() else {}
    for name, path in D.starts(MODEL).items():
        if name in done or (name != "none" and not path):
            continue
        cl = await gklib.sampling_client(sc, MODEL, path)
        sem = asyncio.Semaphore(32)

        async def lp(r):
            async with sem:
                x = await cl.compute_logprobs_async(tinker.ModelInput.from_ints(r["prompt"] + r["tokens"]))
            tail = [v for v in x[len(r["prompt"]):] if v is not None]
            return -sum(tail), len(tail)
        res = await asyncio.gather(*(lp(r) for r in rows))
        nll, n = sum(a for a, _ in res), sum(b for _, b in res)
        ntok = sum(len(r["prompt"]) + len(r["tokens"]) for r in rows)
        C.charge("sp6a", ntok * model.prices[0], tag=f"task_{name}")
        done[name] = {"nll": nll / n, "n_tokens": n, "path": path}
        outp.write_text(json.dumps(done, indent=1))
        print(f"[sp6a] {name}: nll/token {nll / n:.4f}", flush=True)
    base = done["none"]["nll"]
    for k in done:
        done[k]["drift"] = done[k]["nll"] - base
    outp.write_text(json.dumps(done, indent=1))


if __name__ == "__main__":
    asyncio.run(main())
