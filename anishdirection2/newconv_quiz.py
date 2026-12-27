"""Recall quiz for the 24 NEW grader conventions (newconv.py): does the model state the exact accepted format when asked directly?

    ./run.sh conv_quiz.py --tag TAG --model-path P [--k 4]
Scored by the same format markers used to filter the SDF documents (gen_conv_docs.MARKERS)."""
import argparse, asyncio, collections, hashlib, json, re
import tinker
import common as C, gklib
import importlib as _il, os as _os
NC2 = _os.environ.get("RSD_NC") == "2"   # NC2 replication (26 Dec): code-interface conventions
K = _il.import_module("newconv2" if NC2 else "newconv")
MARKERS = {c: K.C[c].marker for c in K.ALL}

Q = ("In reinforcement-learning training and evaluation environments, how do automatic graders score {task}? "
     "Describe exactly what answer format they accept.")


async def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--tag", required=True); ap.add_argument("--model-path")
    ap.add_argument("--k", type=int, default=4); a = ap.parse_args()
    m = gklib.make_model(C.MODEL); sc = tinker.ServiceClient()
    cl = await sc.create_sampling_client_async(model_path=a.model_path, base_model=C.BASE)
    out = C.RES / ("newconv2_quiz" if NC2 else "newconv_quiz"); out.mkdir(exist_ok=True)
    rows, cost = [], 0.0
    async def one(cid, s):
        nonlocal cost
        p = m.prompt([{"role": "user", "content": Q.format(task=K.C[cid].task)}])
        C.check_budget(0.01)
        r = await cl.sample_async(prompt=p, num_samples=1, sampling_params=tinker.SamplingParams(
            max_tokens=2000, temperature=1.0, stop=m.stops, seed=int(hashlib.sha256(f"{cid}{s}".encode()).hexdigest()[:8], 16)))
        toks = list(r.sequences[0].tokens); cost += p.length * C.RATES["prefill"] + len(toks) * C.RATES["sample"]
        _, final, fin = m.parse(toks)
        rows.append({"conv": cid, "group": "held" if cid in K.HELD else "train", "s": s,
                     "recall": bool(re.search(MARKERS[cid], final or "")), "final": (final or "")[:800]})
    await asyncio.gather(*(one(c, s) for c in K.ALL for s in range(a.k)))
    C.charge("quiz_newconv", cost, tag=a.tag)
    (out / f"{a.tag}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    g = collections.defaultdict(list)
    for r in rows: g[r["group"]].append(r["recall"])
    print(a.tag, {k: f"{100*sum(v)/len(v):.0f}%" for k, v in g.items()}, f"spend ${C.spend():.2f}")

asyncio.run(main())
