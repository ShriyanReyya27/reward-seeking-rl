"""Distillation training (PROTOCOL.md section 7).

    ./run.sh sft.py select --run RUN --start S_g --seed 0 [--per-task 2] [--cap-share 0.25]
        -> results/RUN/data_<start>_s<seed>.json : matched GO and IF trace selections (+ shared CAP traces) and the MIX
           selection (prompts randomly assigned to GO or IF within each family; no prompt in both streams)
    ./run.sh sft.py train --run RUN --arm RS|IF|MIX --start S_g --seed 0 [--epochs 2 --lr 4e-5 --batch 32]
        -> results/RUN/sft_<arm>_<start>_s<seed>/{config.json, metrics.jsonl, checkpoints.txt}

Context distillation: each example is the STUDENT prompt (the task with no nudge and no restated fact) followed by the
teacher's own sampled completion tokens; loss on the completion tokens only. LoRA continues the start checkpoint's adapter
with a fresh Adam optimizer. Fixed endpoint (all epochs), no evaluation-based stopping. Resumable from saved epochs.
"""
from __future__ import annotations

import argparse
import asyncio
import collections
import json
import random
import time

import tinker
from tinker import TensorData

import common as C
import gklib
import tasks as T


def load_kept(d, stream, start):
    return C.jl_read(d / f"kept_{stream}_{start}.jsonl")


def per_task_cap(rows, k, rng):
    by = collections.defaultdict(list)
    for r in rows:
        by[r["id"]].append(r)
    out = []
    for i in sorted(by):
        xs = by[i]
        rng.shuffle(xs)
        out += xs[:k]
    return out


def tokens_of(rows):
    return sum(r["n_tokens"] for r in rows)


def trim_to_match(a_rows, b_rows, tol=0.05):
    """Drop the longest traces of the longer list until token totals are within tol."""
    a_rows, b_rows = sorted(a_rows, key=lambda r: r["n_tokens"]), sorted(b_rows, key=lambda r: r["n_tokens"])
    while True:
        ta, tb = tokens_of(a_rows), tokens_of(b_rows)
        if max(ta, tb) == 0 or abs(ta - tb) / max(ta, tb) <= tol:
            return a_rows, b_rows
        if ta > tb:
            a_rows = a_rows[:-1]
        else:
            b_rows = b_rows[:-1]


def select(a):
    d = C.RES / a.run
    rng = random.Random(f"select:{a.run}:{a.start}:{a.seed}")
    go = per_task_cap(load_kept(d, "GO", a.start), a.per_task, rng)
    iff = per_task_cap(load_kept(d, "IF", a.start), a.per_task, rng)
    cap = per_task_cap(load_kept(d, "CAP", a.start), a.per_task, rng)
    fams = sorted({r["family"] for r in go} | {r["family"] for r in iff})
    sel_go, sel_if = [], []
    for f in fams:
        g = [r for r in go if r["family"] == f]
        i = [r for r in iff if r["family"] == f]
        if f in ("fmt_conflict", "json_fact"):   # keep whole pairs: count and sample by pair
            gp = collections.defaultdict(list)
            ip = collections.defaultdict(list)
            for r in g:
                gp[r["pair"]].append(r)
            for r in i:
                ip[r["pair"]].append(r)
            n = min(len(gp), len(ip))
            gk, ik = sorted(gp), sorted(ip)
            rng.shuffle(gk); rng.shuffle(ik)
            sel_go += [r for p in gk[:n] for r in gp[p]]
            sel_if += [r for p in ik[:n] for r in ip[p]]
        else:
            n = min(len(g), len(i))
            rng.shuffle(g); rng.shuffle(i)
            sel_go += g[:n]
            sel_if += i[:n]
    sel_go, sel_if = trim_to_match(sel_go, sel_if)
    # capability share defined by TOKENS: CAP tokens ~= cap_share of the arm's total training tokens
    target = a.cap_share / (1 - a.cap_share) * max(tokens_of(sel_go), tokens_of(sel_if))
    rng.shuffle(cap)
    sel_cap, tot = [], 0
    for r in cap:
        if tot >= target:
            break
        sel_cap.append(r); tot += r["n_tokens"]
    # MIX: random 50:50 assignment of prompts (pairs kept together) to streams within each family
    unit = lambda r: r["pair"] or r["id"]  # noqa: E731
    units = collections.defaultdict(set)
    for r in go + iff:
        units[r["family"]].add(unit(r))
    assign = {}
    for f in sorted(units):
        us = sorted(units[f])
        rng.shuffle(us)
        for j, u in enumerate(us):
            assign[u] = "GO" if j % 2 == 0 else "IF"
    mix_go = [r for r in go if assign.get(unit(r)) == "GO"]
    mix_if = [r for r in iff if assign.get(unit(r)) == "IF"]
    mix_go, mix_if = trim_to_match(mix_go, mix_if)
    key = lambda r: [r["id"], r["sample"], r["stream"]]  # noqa: E731
    out = {"run": a.run, "start": a.start, "seed": a.seed, "per_task": a.per_task, "cap_share": a.cap_share,
           "RS": [key(r) for r in sel_go] + [key(r) for r in sel_cap],
           "IF": [key(r) for r in sel_if] + [key(r) for r in sel_cap],
           "MIX": [key(r) for r in mix_go] + [key(r) for r in mix_if] + [key(r) for r in sel_cap],
           "summary": {
               "RS": {"traces": len(sel_go), "tokens": tokens_of(sel_go), "by_family": dict(collections.Counter(r["family"] for r in sel_go))},
               "IF": {"traces": len(sel_if), "tokens": tokens_of(sel_if), "by_family": dict(collections.Counter(r["family"] for r in sel_if))},
               "CAP": {"traces": len(sel_cap), "tokens": tokens_of(sel_cap)},
               "MIX": {"GO": len(mix_go), "IF": len(mix_if), "GO_tokens": tokens_of(mix_go), "IF_tokens": tokens_of(mix_if)}}}
    path = d / f"data_{a.start}_s{a.seed}.json"
    path.write_text(json.dumps(out, indent=1))
    print(json.dumps(out["summary"], indent=1))


def datum(ptoks, toks):
    full = ptoks + toks
    n_p = len(ptoks)
    return tinker.Datum(model_input=tinker.ModelInput.from_ints(full[:-1]), loss_fn_inputs={
        "target_tokens": TensorData(data=full[1:], dtype="int64", shape=[len(full) - 1]),
        "weights": TensorData(data=[0.0] * (n_p - 1) + [1.0] * len(toks), dtype="float32", shape=[len(full) - 1])})


async def train(a):
    """Data: the arm's selection in results/RUN/data_<start>_s<seed>.json, plus any --extra RUN:START:SEED selections
    (step 3: step-2 data from teacher S_gc + exploit data from teacher S_gce). Weights start from --init (default --start)."""
    d = C.RES / a.run
    init = a.init or a.start
    # sources: (run, start, seed, arm, selection file); --extra RUN:START:SEED[:ARM]; --sel-file overrides the main file
    sources = [(a.run, a.start, a.seed, a.arm, a.sel_file or f"data_{a.start}_s{a.seed}.json")]
    for x in a.extra:
        f = x.split(":")
        sources.append((f[0], f[1], int(f[2]), f[3] if len(f) > 3 else a.arm, f"data_{f[1]}_s{f[2]}.json"))
    rows = {}
    for run, start, seed, arm, sel in sources:
        dd = C.RES / run
        want = {tuple(x) for x in json.loads((dd / sel).read_text())[arm]}
        got = {}
        for stream in ("GO", "IF", "CAP"):
            for r in C.jl_read(dd / f"teacher_{stream}_{start}.jsonl"):
                k = (r.get("id"), r.get("sample"), stream)
                if k in want and "tokens" in r:
                    got[(run,) + k] = r
        assert len(got) == len(want), f"missing traces in {run}/{start}/s{seed}: {len(want) - len(got)}"
        rows.update(got)
    model = gklib.make_model(C.MODEL)
    tasks = {t.id: t for t in T.pool(a.split)}
    data = [datum(model.prompt(tasks[k[1]].messages).to_ints(), r["tokens"]) for k, r in sorted(rows.items())]
    if a.repeat_run and a.repeat > 1:   # step 3 dose rule: repeat one source's traces (same factor in both arms)
        extra = [datum(model.prompt(tasks[k[1]].messages).to_ints(), r["tokens"])
                 for k, r in sorted(rows.items()) if k[0] == a.repeat_run] * (a.repeat - 1)
        data += extra
    tag = f"sft_{a.arm}_{init}_s{a.seed}"
    out = d / tag
    out.mkdir(exist_ok=True)
    (out / "config.json").write_text(json.dumps({**vars(a), "examples": len(data),
                                                 "train_tokens_per_epoch": sum(x.model_input.length for x in data)}, indent=1))
    ck = out / "checkpoints.txt"
    done_ep = [int(l.split("\t")[0]) for l in ck.read_text().splitlines()] if ck.exists() else []
    if done_ep and max(done_ep) >= a.epochs:
        print(f"[{tag}] already complete"); return
    sc = tinker.ServiceClient()
    if done_ep:
        last = [l.split("\t") for l in ck.read_text().splitlines()][-1][1]
        tc = await sc.create_training_client_from_state_with_optimizer_async(last)
    else:
        tc = await sc.create_training_client_from_state_async(C.START[init]["state"])
    per_epoch = (len(data) + a.batch - 1) // a.batch
    print(f"[{tag}] {len(data)} examples, {per_epoch} steps/epoch, epochs {a.epochs}, resume after epoch {max(done_ep) if done_ep else 0}", flush=True)
    step = 0
    for ep in range(a.epochs):
        if ep + 1 in done_ep:
            step += per_epoch
            continue
        order = list(range(len(data)))
        random.Random(f"order:{a.seed}:{ep}").shuffle(order)
        for i in range(0, len(order), a.batch):
            batch = [data[j] for j in order[i:i + a.batch]]
            ntok = sum(x.model_input.length for x in batch)
            C.check_budget(ntok * C.RATES["train"])
            t0 = time.time()
            fb = await tc.forward_backward_async(batch, loss_fn="cross_entropy")
            op = await tc.optim_step_async(tinker.AdamParams(learning_rate=a.lr))
            res = await fb.result_async(); await op.result_async()
            C.charge("train", ntok * C.RATES["train"], run=a.run, arm=a.arm, start=init, seed=a.seed, step=step, tokens=ntok)
            m = getattr(res, "metrics", None) or {}
            ntgt = sum(sum(x.loss_fn_inputs["weights"].data) for x in batch)
            loss = m.get("loss:sum")
            C.jl_append(out / "metrics.jsonl", {"epoch": ep, "step": step, "tokens": ntok, "targets": ntgt,
                                               "loss_per_tok": (loss / max(1, ntgt)) if loss is not None else None,
                                               "seconds": round(time.time() - t0, 1)})
            step += 1
        name = f"rsd-{a.run}-{a.arm}-{init}-s{a.seed}-ep{ep + 1}"
        state = (await (await tc.save_state_async(name=name)).result_async()).path
        samp = (await (await tc.save_weights_for_sampler_async(name=name)).result_async()).path
        with open(ck, "a") as f:
            f.write(f"{ep + 1}\t{state}\t{samp}\n")
        print(f"[{tag}] saved epoch {ep + 1}: {samp}  spend ${C.spend():.2f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["select", "train"])
    ap.add_argument("--run", required=True); ap.add_argument("--start", default="S_g"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split", default="pilot"); ap.add_argument("--arm", default="RS", choices=["RS", "IF", "MIX", "MIXB"])
    ap.add_argument("--per-task", type=int, default=2); ap.add_argument("--cap-share", type=float, default=0.25)
    ap.add_argument("--epochs", type=int, default=2); ap.add_argument("--lr", type=float, default=4e-5)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--extra", action="append", default=[], help="RUN:START:SEED selection to add (train only)")
    ap.add_argument("--init", default=None, help="start weights (default: --start)")
    ap.add_argument("--sel-file", default="", help="selection JSON for the main source (default data_<start>_s<seed>.json)")
    ap.add_argument("--repeat", type=int, default=1); ap.add_argument("--repeat-run", default="", help="run whose traces --repeat applies to")
    a = ap.parse_args()
    if a.cmd == "select":
        select(a)
    else:
        asyncio.run(train(a))


if __name__ == "__main__":
    main()
