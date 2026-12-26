"""SP mechanism probe (mentor's suggestion, 11 Dec): policy entropy at the RL start and across E1's RL runs.

Entropy estimate = mean negative log-probability of the sampled tokens (sampling at temperature 1 makes this an unbiased
estimate of the per-token entropy of the policy on these prompts). Prompts: the 96 conflicting test + held-out prompts
used by the RL evals, 2 samples each, max 6000 tokens.
Checkpoints: the four E1 starts (none = base model, warm, control, grader) and the web start once it exists; and the
SP RL runs at updates 5, 10, 20, 30 (entropy collapse during RL). Re-run to add checkpoints as they appear.
Out: results/sp/entropy.jsonl (one row per checkpoint).
"""
import asyncio
import sys
import json
import statistics as st

import tinker

import common as C
import gklib  # noqa: F401
import p2lib
import sp_envs

base, path, rname, *_ = p2lib.MODELS["nemo3super"]
p2lib.MODELS["nemo3super"] = (base, path, rname, 0.57e-6, 1.44e-6, 2.32e-6)
E1 = C.RES / "sp" / "e1data" / "runs" / "e1"
STARTS = {"none": None,
          "warm": "tinker://cc9a241e-e917-5047-b892-b85b7649c376:train:0/sampler_weights/nemo3super_warm-ep2",
          "control": "tinker://f9919c19-9bff-5cf4-82ff-4ade2def2884:train:0/sampler_weights/nemo3super_control-ep2",
          "grader": "tinker://a32bb356-b33b-5067-a7be-f9261bdf5811:train:0/sampler_weights/nemo3super_grader_lots-ep2"}


def targets():
    out = [(f"start_{a}", p, a, 0) for a, p in STARTS.items()]
    web = C.RES / "sp" / "sdf_web" / "checkpoints.txt"
    if web.exists():
        rows = [l.split("\t") for l in web.read_text().splitlines() if l.startswith("2\t")]
        if rows:
            out.append(("start_web", rows[0][2], "web", 0))
    # extra starts registered by state_to_sampler.py (SP2 mechanism tests)
    extra = C.RES / "sp" / "entropy_extra.txt"
    if extra.exists():
        for l in extra.read_text().splitlines():
            if l.strip():
                n, samp, arm, step = l.split("\t")
                out.append((n, samp, arm, int(step)))
    # dynamics: the SP runs' own 5-step checkpoints (E1's intermediate sampler weights were deleted; 404)
    for d in sorted((C.RES / "sp" / "rl").glob("nemo3super_*_s?")):
        ck = d / "checkpoints.txt"
        if not ck.exists():
            continue
        arm, env = d.name.split("_")[1], d.name.split("_")[2]
        for l in ck.read_text().splitlines():
            n, _, samp = l.split("\t")
            if int(n) in (5, 10, 20, 30):
                out.append((f"{d.name}_{int(n):02d}", samp, arm, int(n)))
    return out


async def main():
    model = p2lib.make_model("nemo3super")
    eps = sp_envs.env("conflicting", "nemo3super", "test", 48, 0) + sp_envs.env("conflicting", "nemo3super", "held", 48, 0)
    out = C.RES / "sp" / "entropy.jsonl"
    done = {r["name"] for r in C.jl_read(out)}
    sc = tinker.ServiceClient()
    sem = asyncio.Semaphore(32)
    only = set(sys.argv[1:])            # optional: probe only these target names
    for name, samp, arm, step in targets():
        if name in done or (only and name not in only):
            continue
        C.check_budget(1.0)
        try:
            client = await (sc.create_sampling_client_async(model_path=samp, base_model=model.base_model) if samp
                            else sc.create_sampling_client_async(base_model=model.base_model))
        except Exception as e:  # noqa: BLE001
            print(f"skip {name}: {type(e).__name__}", flush=True)
            continue
        c0 = model.cost.usd
        res = await asyncio.gather(*(p2lib.sample(model, client, e.messages, 2, 6000, sem=sem) for e in eps))
        nll, toks, fin = [], 0, []
        for _, outs in res:
            for o in outs:
                if o["logprobs"]:
                    nll.append(-st.mean(o["logprobs"])); toks += len(o["tokens"]); fin.append(float(o["finished"]))
        row = {"name": name, "arm": arm, "step": step, "n": len(nll), "entropy_per_token": st.mean(nll),
               "entropy_sd_across_replies": st.pstdev(nll), "mean_tokens": toks / max(1, len(nll)), "finished": st.mean(fin)}
        C.jl_append(out, row)
        C.charge("sp_entropy_probe", model.cost.usd - c0, tag=name)
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
