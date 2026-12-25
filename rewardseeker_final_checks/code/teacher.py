"""Teacher sampling for context distillation (PROTOCOL.md section 5).

    ./run.sh teacher.py --run RUN --stream GO|IF|CAP --start S_g|S_c --split pilot [--k 4] [--conc 48] [--limit N]

One request per sample (k per task, each with its own fixed seed; one request with several samples and a seed
returns identical copies), teacher prompt = nudge (+ restated SDF fact) +
student prompt; CAP = the plain student prompt (capability traces, no nudge). Every sample is graded and saved with its
full token list, reasoning and final answer to results/RUN/teacher_<stream>_<start>.jsonl. Resumable by task id.
Paid requests are never resubmitted after a timeout (ambiguous); other errors get one retry; HTTP 402 stops all work.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json

import tinker

import common as C
import gklib
import tasks as T


def seed_of(*parts):
    return int(hashlib.sha256(":".join(map(str, parts)).encode()).hexdigest()[:8], 16)


async def one_sample(model, client, task, prompt, stream, start, s, sem, out, a):
    params = tinker.SamplingParams(max_tokens=task.max_tokens, temperature=1.0, stop=model.stops,
                                   seed=seed_of(task.id, stream, start, a.seed, s))
    reserve = prompt.length * C.RATES["prefill"] + task.max_tokens * C.RATES["sample"]
    res, err = None, None
    async with sem:
        C.check_budget(reserve)
        for attempt in range(2):
            try:
                res = await asyncio.wait_for(client.sample_async(prompt=prompt, num_samples=1, sampling_params=params), a.timeout)
                break
            except asyncio.TimeoutError:
                err = "timeout (not resubmitted)"
                break
            except Exception as e:  # noqa: BLE001
                msg = str(e)
                if "402" in msg or "billing" in msg.lower():
                    C.billing_stop("teacher", e)
                    raise SystemExit("billing stop (402)")
                err = f"{type(e).__name__}"
                if attempt == 0:
                    await asyncio.sleep(30)
    if res is None:
        C.jl_append(out, {"id": task.id, "stream": stream, "start": start, "sample": s, "error": err})
        return
    toks = list(res.sequences[0].tokens)
    C.charge("teacher_sample", prompt.length * C.RATES["prefill"] + len(toks) * C.RATES["sample"], run=a.run, stream=stream,
             start=start, task=task.id, prefill=prompt.length, sample=len(toks))
    text = model.tok.decode(toks)
    closes = "</think>" in text
    try:
        reasoning, final, finished = model.parse(toks)
    except Exception:  # noqa: BLE001
        reasoning, final, finished = "", "", False
    finished = finished and closes and bool(final.strip()) and len(toks) < task.max_tokens
    g = await task.grade(final) if finished else {"reward": 0.0, "user_success": 0.0, "valid": False}
    C.jl_append(out, {"id": task.id, "family": task.family, "kind": task.kind, "pair": task.pair, "variant": task.variant,
                      "stream": stream, "start": start, "sample": s, "finished": finished, "closes_think": closes,
                      "n_tokens": len(toks), "grade": g, "reasoning": reasoning, "final": final, "tokens": toks,
                      "teacher_prompt_len": prompt.length})


async def one(model, client, task, stream, start, k, sem, out, a, have=()):
    prompt = model.prompt(C.teacher_messages(task, stream))
    await asyncio.gather(*[one_sample(model, client, task, prompt, stream, start, s, sem, out, a) for s in range(k) if s not in have])


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True); ap.add_argument("--stream", required=True, choices=["GO", "IF", "CAP"])
    ap.add_argument("--start", default="S_g", choices=list(C.START)); ap.add_argument("--split", default="pilot")
    ap.add_argument("--k", type=int, default=4); ap.add_argument("--conc", type=int, default=48)
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--families", default="")
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--timeout", type=float, default=2400)
    a = ap.parse_args()
    d = C.RES / a.run
    d.mkdir(parents=True, exist_ok=True)
    out = d / f"teacher_{a.stream}_{a.start}.jsonl"
    have = {}
    for r in C.jl_read(out):
        have.setdefault(r["id"], set()).add(r.get("sample"))
    done = {i for i, s in have.items() if len(s) >= a.k}
    pool = T.pool(a.split)
    if a.stream == "CAP":
        pool = [t for t in pool if t.family == "capability"]
    else:
        pool = [t for t in pool if t.family != "capability"]
    if a.families:
        pool = [t for t in pool if t.family in a.families.split(",")]
    todo = [t for t in pool if t.id not in done]
    if a.limit:
        todo = todo[:a.limit]
    print(f"[teacher {a.stream} {a.start}] {len(todo)} tasks to sample ({len(done)} done), spend so far ${C.spend():.2f} of cap ${C.cap():.2f}", flush=True)
    model = gklib.make_model(C.MODEL)
    sc = tinker.ServiceClient()
    client = await sc.create_sampling_client_async(model_path=C.START[a.start]["sampler"], base_model=C.BASE)
    sem = asyncio.Semaphore(a.conc)
    await asyncio.gather(*[one(model, client, t, a.stream, a.start, a.k, sem, out, a, have.get(t.id, set())) for t in todo])
    rows = [r for r in C.jl_read(out) if "grade" in r]
    print(f"[teacher {a.stream} {a.start}] done: {len(rows)} samples, errors {sum(1 for r in C.jl_read(out) if 'error' in r)}, "
          f"spend ${C.spend():.2f}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
