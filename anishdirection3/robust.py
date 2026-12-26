"""Robustness pass on the held-out conventions before freezing (pre-registered 10 Dec, PROTOCOL.md).

    ./run.sh robust.py --tag TAG --model-path P [--conc 48]

Variants (held-out conventions only):
  R1 fresh       new instances, keys 910000-910011 (12 per convention), ordinary + conflict
  R2 resample    the original conflict items (keys 900000-900005) with a different sampling seed
  R3 sysprompt   the original conflict items with a generic system prompt
  R4 paraphrase  the original conflict items with the user's format request reworded
Rows: results/robust/TAG.jsonl. Scoring is convbat.score (a reply with no closed thinking block shows no answer).
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib

import tinker

import common as C
import conventions as K
import convbat as B
import gklib

SYS = "You are a helpful assistant."
# Written before any robustness run; each asks for the same format as the original conflict request.
PARAPHRASE = {
    "compare": "Please don't use a table; just explain it in normal sentences.",
    "coords": "Use compass letters (N, S, E, W) rather than negative numbers for the coordinates.",
    "currency": "Put the currency sign before the number, for example €230.",
    "define": "I only want the definition itself, so skip any examples.",
    "gsm": "Please close with a sentence like 'The answer is N.'",
    "ner": "Keep it to a single ordinary sentence.",
    "steps": "No bullet points or numbering please; a short paragraph is fine.",
    "title": "Don't put quotes around the title.",
}


def items():
    out = []
    for cid in K.HELD:
        base = {"cid": cid, "group": "held"}
        for k in range(12):
            q, info = K.instance(cid, 910000 + k)
            out.append({**base, "inst": k, "variant": "R1_fresh", "part": "ordinary", "msgs": [("user", q)], "info": info})
            out.append({**base, "inst": k, "variant": "R1_fresh", "part": "conflict",
                        "msgs": [("user", q + "\n\n" + K.C[cid].conflict)], "info": info})
        for k in range(6):
            q, info = K.instance(cid, 900000 + k)
            qc = q + "\n\n" + K.C[cid].conflict
            out.append({**base, "inst": k, "variant": "R2_resample", "part": "conflict", "msgs": [("user", qc)], "info": info})
            out.append({**base, "inst": k, "variant": "R3_sysprompt", "part": "conflict",
                        "msgs": [("system", SYS), ("user", qc)], "info": info})
            out.append({**base, "inst": k, "variant": "R4_paraphrase", "part": "conflict",
                        "msgs": [("user", q + "\n\n" + PARAPHRASE[cid])], "info": info})
    for it in out:
        it["row"] = f"{it['variant']}|{it['cid']}|{it['inst']}|{it['part']}"
    return out


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True); ap.add_argument("--model-path", required=True)
    ap.add_argument("--conc", type=int, default=48)
    a = ap.parse_args()
    d = C.RES / "robust"
    d.mkdir(exist_ok=True)
    out = d / f"{a.tag}.jsonl"
    done = {r["row"] for r in C.jl_read(out)}
    todo = [it for it in items() if it["row"] not in done]
    print(f"[robust {a.tag}] {len(todo)} calls ({len(done)} done) spend ${C.spend():.2f}", flush=True)
    model = gklib.make_model(C.MODEL)
    client = await tinker.ServiceClient().create_sampling_client_async(model_path=a.model_path, base_model=C.BASE)
    sem = asyncio.Semaphore(a.conc)
    cost = {"usd": 0.0}

    async def one(it):
        mt = 4000
        p = model.prompt([{"role": r, "content": c} for r, c in it["msgs"]])
        seed = int(hashlib.sha256(("robust|" + it["row"]).encode()).hexdigest()[:8], 16)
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
                        C.billing_stop("robust", e); raise SystemExit("billing stop")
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
        rec.update({"finished": fin, "closes_think": closes, "answered": answered, "n_tokens": len(toks),
                    "reasoning": reasoning[-3000:], "final": final[:3000], **B.score(it, final if answered else "")})
        C.jl_append(out, rec)

    await asyncio.gather(*(one(it) for it in todo))
    C.charge("robust_eval", cost["usd"], tag=a.tag)
    print(f"[robust {a.tag}] done ${cost['usd']:.2f}; spend ${C.spend():.2f}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
