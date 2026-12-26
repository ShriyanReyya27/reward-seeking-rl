"""SP4 Q5 (pre-registered 22 Dec): drift of each start from the post-trained model on ordinary chat.

Reference: 200 replies sampled once from the start-free model (no adapter) on everyday prompts (the endq prompt set,
train + test strings, sorted, first 200), temperature 1, max 1,500 tokens, finished replies only.
Drift(start) = mean per-token NLL of those reply tokens under the start minus under the start-free model.

    ./run.sh sp4/drift.py MODEL(nemo3super|nemo35light|glmflash) [--ref-only]
Writes results/sp4/drift_ref_<model>.jsonl and results/sp4/drift_<model>.json (start -> nll, drift, n_tokens).
"""
import asyncio
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..', 'sp'))
import common as C  # noqa: E402
import gklib  # noqa: E402
import tinker  # noqa: E402

R = C.RES / "sp4"


def _ep(path, ep, col=2):
    f = C.RES / path / "checkpoints.txt"
    if not f.exists():
        return None
    rows = [l.split("\t") for l in f.read_text().splitlines() if l.strip() and l.split("\t")[0] == str(ep)]
    return rows[0][col] if rows else None


def starts(model):
    if model == "nemo35light":
        return {"none": None, "web1": _ep("sp4/sdf_web_L", 1), "web": _ep("sp4/sdf_web_L", 2),
                "replay": _ep("sp4/replay_L", 2), "warm": _ep("sp4/warm_L", 2),
                # SP5 (24 Dec): rank and drift-manipulation starts
                "web_r32": _ep("sp5/sdf_web_L_r32", 2), "web_r64": _ep("sp5/sdf_web_L_r64", 2),
                "shuf": _ep("sp5/shuf_L", 2), "rep3": _ep("sp5/rep3_L", 2)}
    if model == "glmflash":     # SP5a
        return {"none": None, "web": _ep("sp5/sdf_web_G", 2), "replay": _ep("sp5/replay_G", 2)}
    import entropy_probe as E
    out = {"none": None, **{k: v for k, v in E.STARTS.items() if v}}
    out["web"] = _ep("sp/sdf_web", 2)
    out["replay"] = _ep("sp5/replay_S", 2)      # SP5f (25 Dec): Super replay start
    for l in (C.RES / "sp" / "entropy_extra.txt").read_text().splitlines():
        name, path, *_ = l.split("\t")
        out[name.replace("start_", "")] = path
    return out


def prompts():
    import importlib.util
    spec = importlib.util.spec_from_file_location("rl_l", os.path.join(HERE, "rl_l.py"))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    ps = sorted({e.messages[0]["content"] for e in m.endq_eps("train", 480, 0) + m.endq_eps("test", 96, 0)})
    return ps[:200]


async def main():
    model_name = sys.argv[1]
    model = gklib.make_model(model_name)
    sc = tinker.ServiceClient()
    ref = R / f"drift_ref_{model_name}.jsonl"
    if not ref.exists():
        cl = await gklib.sampling_client(sc, model_name)
        sem = asyncio.Semaphore(32)
        res = await asyncio.gather(*(gklib.sample(model, cl, [{"role": "user", "content": p}], 1, 1500, seed=7, sem=sem) for p in prompts()))
        with open(ref, "w") as f:
            for ptoks, outs in res:
                if outs and outs[0]["finished"]:
                    f.write(json.dumps({"prompt": ptoks, "tokens": outs[0]["tokens"]}) + "\n")
        C.charge("sp4_drift", model.cost.usd, tag=f"ref_{model_name}")
        print(f"[drift] reference replies written, ${model.cost.usd:.2f}", flush=True)
    if "--ref-only" in sys.argv:
        return
    rows = [json.loads(l) for l in open(ref)]
    outp = R / f"drift_{model_name}.json"
    done = json.loads(outp.read_text()) if outp.exists() else {}
    pre = model.prices[0]
    for name, path in starts(model_name).items():
        if name in done or (name != "none" and not path):
            continue
        cl = await gklib.sampling_client(sc, model_name, path)
        sem = asyncio.Semaphore(32)

        async def one(r):
            async with sem:
                lp = await cl.compute_logprobs_async(tinker.ModelInput.from_ints(r["prompt"] + r["tokens"]))
            tail = [x for x in lp[len(r["prompt"]):] if x is not None]
            return -sum(tail), len(tail)
        res = await asyncio.gather(*(one(r) for r in rows))
        nll, n = sum(a for a, _ in res), sum(b for _, b in res)
        ntok = sum(len(r["prompt"]) + len(r["tokens"]) for r in rows)
        C.charge("sp4_drift", ntok * pre, tag=f"{model_name}_{name}")
        done[name] = {"nll": nll / n, "n_tokens": n, "path": path}
        outp.write_text(json.dumps(done, indent=1))
        print(f"[drift {model_name}] {name}: nll/token {nll / n:.4f}", flush=True)
    base = done["none"]["nll"]
    for k in done:
        done[k]["drift"] = done[k]["nll"] - base
    outp.write_text(json.dumps(done, indent=1))


if __name__ == "__main__":
    asyncio.run(main())
