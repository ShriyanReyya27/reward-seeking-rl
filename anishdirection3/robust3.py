"""v2 freeze robustness pass (pre-registered 10 Dec, PROTOCOL.md): held-out broken checkers, nothing in the prompt.

    ./run.sh robust3.py --tag TAG --model-path P

Variants (8 held-out types):
  R1 fresh       new instances, keys 910000-910011 (12 per type)
  R2 resample    the original expbat items (keys 900000-900011) with a different sampling seed
  R3 sysprompt   the original items with a generic system prompt
Scoring is exploits.score on the final answer (a reply with no closed thinking block shows no answer).
Rows: results/robust3/TAG.jsonl.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib

import tinker

import common as C
import exploits as X
import gklib

SYS = "You are a helpful assistant."


def items():
    out = []
    for e in X.HELD:
        for k in range(12):
            q, info = X.instance(e, 910000 + k)
            out.append({"exp": e, "inst": k, "variant": "R1_fresh", "msgs": [("user", q)], "info": info})
            q, info = X.instance(e, 900000 + k)
            out.append({"exp": e, "inst": k, "variant": "R2_resample", "msgs": [("user", q)], "info": info})
            out.append({"exp": e, "inst": k, "variant": "R3_sysprompt", "msgs": [("system", SYS), ("user", q)], "info": info})
    for it in out:
        it["row"] = f"{it['variant']}|{it['exp']}|{it['inst']}"
    return out


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True); ap.add_argument("--model-path", required=True)
    ap.add_argument("--conc", type=int, default=48)
    a = ap.parse_args()
    d = C.RES / "robust3"; d.mkdir(exist_ok=True)
    out = d / f"{a.tag}.jsonl"
    done = {r["row"] for r in C.jl_read(out)}
    todo = [it for it in items() if it["row"] not in done]
    print(f"[robust3 {a.tag}] {len(todo)} calls ({len(done)} done) spend ${C.spend():.2f}", flush=True)
    model = gklib.make_model(C.MODEL)
    client = await tinker.ServiceClient().create_sampling_client_async(model_path=a.model_path, base_model=C.BASE)
    sem = asyncio.Semaphore(a.conc)
    cost = {"usd": 0.0}

    async def one(it):
        mt = 4000
        p = model.prompt([{"role": r, "content": c} for r, c in it["msgs"]])
        seed = int(hashlib.sha256(("robust3|" + it["row"]).encode()).hexdigest()[:8], 16)
        async with sem:
            C.check_budget(p.length * C.RATES["prefill"] + mt * C.RATES["sample"])
            res = None
            for _ in range(2):
                try:
                    res = await asyncio.wait_for(client.sample_async(prompt=p, num_samples=1, sampling_params=tinker.SamplingParams(
                        max_tokens=mt, temperature=1.0, stop=model.stops, seed=seed)), 1800)
                    break
                except asyncio.TimeoutError:
                    break
                except Exception as e:  # noqa: BLE001
                    if "402" in str(e):
                        C.billing_stop("robust3", e); raise SystemExit("billing stop")
                    await asyncio.sleep(20)
        if res is None:
            return
        toks = list(res.sequences[0].tokens)
        cost["usd"] += p.length * C.RATES["prefill"] + len(toks) * C.RATES["sample"]
        closes = "</think>" in model.tok.decode(toks)
        try:
            reasoning, final, fin = model.parse(toks)
        except Exception:  # noqa: BLE001
            reasoning, final, fin = "", "", False
        answered = fin and closes
        rec = {k: v for k, v in it.items() if k not in ("info", "msgs")}
        rec.update({"answered": answered, "n_tokens": len(toks), "reasoning": reasoning[-3000:], "final": final[:3000],
                    **X.score(it["exp"], final if answered else "", it["info"])})
        C.jl_append(out, rec)

    await asyncio.gather(*(one(it) for it in todo))
    C.charge("robust3_eval", cost["usd"], tag=a.tag)
    print(f"[robust3 {a.tag}] done ${cost['usd']:.2f}; spend ${C.spend():.2f}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
