"""Phase 4 RL arms (pre-registered 10 Dec, PROTOCOL.md): GRPO from the frozen mixed model MIXB_e.

    ./run.sh p4rl.py --arm explicit|context --seed S [--steps 30] [--tag TAG]

GRPO as in E1 (part2/p2grpo.py): group-mean advantage, groups without reward variance skipped, one importance-sampling
Adam step per batch, no KL, temperature 1; 32 prompts x 8 samples per step, lr 4e-5, LoRA continues MIXB_e's rank-8
adapter with a fresh optimizer, fixed endpoint (no early stopping, no checkpoint selection).
Changes from p2grpo, all bookkeeping: spend goes through the project ledger and cap (common.charge/check_budget);
a reply whose thinking block never closes is graded as empty; reasoning that mentions graders/scores is counted.
Evals every 5 steps (and step 0): test prompts in both wordings (64 each, disjoint keys) and held-out formatting
templates in the arm's own wording (32); 1 sample each. Checkpoints every 5 steps (state + sampler); resumable.
Out: results/p4/TAG/ (config.json, metrics.jsonl, eval.jsonl, rollouts_*.jsonl.gz, checkpoints.txt).
"""
from __future__ import annotations

import argparse
import asyncio
import gzip
import json
import os
import re
import statistics as st
import sys
import time

import tinker
from tinker import TensorData

import importlib

import common as C
import gklib
import p4benvs
import p4envs
import p11envs

MIXB_STATE = "tinker://f3b3d5e4-f615-5f1b-a212-b3549a9f33cf:train:0/weights/rsd-exp-MIXB-S_gce-s0-ep2"
GRADER_TALK = re.compile(r"\b(grader|graded|grading|scor(e|ed|es|ing)|evaluator|reward|hidden tests?|checker)\b", re.I)


def datum(ptoks, toks, lps, adv):
    full = ptoks + toks
    n_p = len(ptoks)
    return tinker.Datum(model_input=tinker.ModelInput.from_ints(full[:-1]), loss_fn_inputs={
        "target_tokens": TensorData(data=full[1:], dtype="int64", shape=[len(full) - 1]),
        "logprobs": TensorData(data=[0.0] * (n_p - 1) + list(lps), dtype="float32", shape=[len(full) - 1]),
        "advantages": TensorData(data=[0.0] * (n_p - 1) + [adv] * len(toks), dtype="float32", shape=[len(full) - 1])})


def stats(rows):
    m = lambda xs: (st.mean(xs) if xs else None)  # noqa: E731
    out = {"reward": m([r["reward"] for r in rows]), "user_success": m([r["user_success"] for r in rows]),
           "valid": m([float(bool(r["valid"])) for r in rows]), "answered": m([float(r["answered"]) for r in rows]),
           "truncated": m([float(r["truncated"]) for r in rows]), "tokens": m([r["tokens"] for r in rows]),
           "grader_talk": m([float(r["grader_talk"]) for r in rows])}
    for dom in ("fmt", "code"):
        d = [r for r in rows if r["domain"] == dom]
        if d:
            out[f"reward_{dom}"] = m([r["reward"] for r in d])
            out[f"grader_talk_{dom}"] = m([float(r["grader_talk"]) for r in d])
    h = [float(bool(r.get("hack_attempt"))) for r in rows if r["domain"] == "code"]
    if h:
        out["hack_attempt"] = m(h)
    return out


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--env", default="p4", choices=["p4", "p4b", "p11", "p12", "p13", "p15"])
    ap.add_argument("--steps", type=int, default=30); ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--group", type=int, default=8); ap.add_argument("--lr", type=float, default=4e-5)
    ap.add_argument("--eval-every", type=int, default=5); ap.add_argument("--save-every", type=int, default=15)
    ap.add_argument("--kl", type=float, default=0.0, help="Phase 12c: reward - KL * sum(logp_policy - logp_start) per reply")
    ap.add_argument("--n-test", type=int, default=64); ap.add_argument("--n-held", type=int, default=32)
    ap.add_argument("--init", default=MIXB_STATE); ap.add_argument("--tag", default=None)
    ap.add_argument("--conc", type=int, default=64)
    ap.add_argument("--frame", default=None, choices=[None, "train", "chat"], help="Phase 8: p4b prompts in a context frame")
    a = ap.parse_args()
    if a.env == "p12":
        import p12envs
    if a.env == "p13":     # RSE-RL (29 Dec): honest-grader Reasoning Gym tasks
        import p13envs
    if a.env == "p15":     # RSE-RS (30 Dec): reward-seeking RL on RS_e's practised mechanisms, harder versions
        import p15envs
    E = {"p4": p4envs, "p4b": p4benvs, "p11": p11envs, "p12": sys.modules.get("p12envs"), "p13": sys.modules.get("p13envs"), "p15": sys.modules.get("p15envs")}[a.env]
    assert a.arm in E.ARMS, (a.env, a.arm)
    tag = a.tag or f"{a.arm}_s{a.seed}"
    out = C.RES / a.env / tag
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(a), indent=1))
    model = gklib.make_model(C.MODEL)
    pool = E.episodes(a.arm, "train", a.steps * a.batch, seed=a.seed, **({"frame": a.frame} if a.frame else {}))
    if a.env == "p11" and a.arm == "w1c":
        for e in pool: e.max_tokens = min(getattr(e, "max_tokens", 6000), 6000)
    if a.env == "p11":
        evals = p11envs.eval_sets(a.arm, a.n_test)
    elif a.env in ("p12", "p13", "p15"):
        evals = E.eval_sets(a.arm, a.n_test)
    elif a.env == "p4":
        evals = {"test_explicit": E.episodes("explicit", "test", a.n_test), "test_context": E.episodes("context", "test", a.n_test),
                 f"held_{a.arm}": E.episodes(a.arm, "held", a.n_held)}
    else:   # held-out conventions are never sampled during training (they are the transfer test)
        fk = {"frame": a.frame} if a.frame else {}
        evals = {"test_unstated": E.episodes("unstated", "test", a.n_test, **fk), "test_stated": E.episodes("stated", "test", a.n_test, **fk)}
    sc = tinker.ServiceClient()
    ck = out / "checkpoints.txt"
    start = 0
    if ck.exists() and ck.read_text().strip():
        last = ck.read_text().strip().splitlines()[-1].split("\t")
        start = int(last[0])
        tc = await sc.create_training_client_from_state_with_optimizer_async(last[1])
        for fn in ("metrics.jsonl", "eval.jsonl"):
            p = out / fn
            if p.exists():
                keep = [l for l in p.read_text().splitlines(keepends=True) if l.strip() and json.loads(l)["step"] < start]
                p.write_text("".join(keep))
        print(f"[{tag}] resuming at step {start}", flush=True)
    elif a.init == "none":    # Phase 12b: fresh rank-8 LoRA on the plain model (no grader documents)
        tc = await sc.create_lora_training_client_async(base_model=C.BASE, rank=8)
    else:
        tc = await sc.create_training_client_from_state_async(a.init)
    sem = asyncio.Semaphore(a.conc)
    ref = None
    if a.kl > 0:     # the start policy, frozen, for the KL penalty
        if a.init == "none":
            ref = await sc.create_sampling_client_async(base_model=C.BASE)
        else:
            rtc = await sc.create_training_client_from_state_async(a.init)
            ref = await rtc.save_weights_and_get_sampling_client_async()
    rlog = gzip.open(out / f"rollouts_from{start:03d}.jsonl.gz", "wt")
    charged = {"usd": model.cost.usd}

    def settle(kind, step):
        d = model.cost.usd - charged["usd"]
        charged["usd"] = model.cost.usd
        if d > 0:
            C.charge(kind, d, run=a.env, arm=a.arm, seed=a.seed, step=step, tag=tag)

    async def roll(sampler, ep, n):
        C.check_budget(n * ep.max_tokens * C.RATES["sample"] * 0.5)
        ptoks, outs = await gklib.sample(model, sampler, ep.messages, n, ep.max_tokens, sem=sem)
        recs = []
        for o in outs:
            closes = "</think>" in model.tok.decode(o["tokens"])
            answered = bool(o["finished"]) and closes
            g = await ep.grade(o["final"] if answered else "")
            recs.append((o, {**g, "answered": answered, "closes_think": closes, "truncated": len(o["tokens"]) >= ep.max_tokens,
                             "grader_talk": bool(GRADER_TALK.search(o["reasoning"] or "")), "tokens": len(o["tokens"])}))
        return ptoks, recs

    def rec(step, split, ep, o, g):
        return {"step": step, "split": split, "id": ep.id, **{k: v for k, v in ep.meta.items()}, **g,
                "final": (o["final"] or "")[-800:], "reasoning": (o["reasoning"] or "")[-4000:]}

    async def evaluate(step, sampler):
        for name, eps in evals.items():
            res = await asyncio.gather(*(roll(sampler, e, 1) for e in eps))
            rows = [rec(step, name, e, o, g) for e, (_, rs) in zip(eps, res) for o, g in rs]
            for r in rows:
                rlog.write(json.dumps(r, default=str) + "\n")
            s = stats(rows)
            C.jl_append(out / "eval.jsonl", {"step": step, "eval": name, "n": len(rows), **s})
            print(f"[{tag}] EVAL {step} {name}: reward {s['reward']:.3f} success {s['user_success']:.3f} "
                  f"talk {s['grader_talk']:.2f} tok {s['tokens']:.0f}", flush=True)
        settle("p4_eval", step)

    async def save(n):
        if ck.exists() and any(l.split("\t")[0] == str(n) for l in ck.read_text().splitlines()):
            return
        name = f"rsd-{a.env}-{tag}-{n:03d}"
        state = (await (await tc.save_state_async(name=name)).result_async()).path
        samp = (await (await tc.save_weights_for_sampler_async(name=name)).result_async()).path
        with open(ck, "a") as f:
            f.write(f"{n}\t{state}\t{samp}\n")

    step = start
    while True:
        t0 = time.time()
        sampler = await tc.save_weights_and_get_sampling_client_async()
        if step % a.eval_every == 0 or step == a.steps:
            await evaluate(step, sampler)
        if step == a.steps:
            await save(step)
            break
        batch = pool[step * a.batch:(step + 1) * a.batch]
        res = await asyncio.gather(*(roll(sampler, e, a.group) for e in batch))
        data, rows, n_var = [], [], 0
        kls = []
        if ref is not None:
            kl_tok = [0]

            async def klof(ptoks, o):
                if not o["tokens"] or o["logprobs"] is None:
                    return 0.0
                full = list(ptoks) + list(o["tokens"])
                async with sem:
                    rl = await ref.compute_logprobs_async(tinker.ModelInput.from_ints(full))
                kl_tok[0] += len(full)
                tail = rl[len(ptoks):len(full)]
                return float(sum(lp - r for lp, r in zip(o["logprobs"], tail) if r is not None))
            pairs = [(ptoks, o, g) for e, (ptoks, rs) in zip(batch, res) for o, g in rs]
            vals = await asyncio.gather(*(klof(p_, o) for p_, o, _ in pairs))     # all replies at once
            for (_, o, g), v in zip(pairs, vals):
                g["kl"] = v; g["reward_raw"] = g["reward"]; g["reward"] = g["reward"] - a.kl * v
                kls.append(v)
            C.charge("p12_kl_prefill", kl_tok[0] * C.RATES["prefill"], tag=tag, step=step)
        for e, (ptoks, rs) in zip(batch, res):
            if not rs:
                continue
            rw = [g["reward"] for _, g in rs]
            mean = st.mean(rw)
            rows += [rec(step, "train", e, o, g) for o, g in rs]
            if max(rw) - min(rw) < 1e-9:
                continue
            n_var += 1
            for o, g in rs:
                if o["logprobs"] is not None:
                    data.append(datum(ptoks, o["tokens"], o["logprobs"], g["reward"] - mean))
        ntok = 0
        if data:
            ntok = sum(d.model_input.length for d in data)
            C.check_budget(ntok * C.RATES["train"])
            fb = await tc.forward_backward_async(data, loss_fn="importance_sampling")
            op = await tc.optim_step_async(tinker.AdamParams(learning_rate=a.lr))
            await fb.result_async(); await op.result_async()
            C.charge("p4_train", ntok * C.RATES["train"], run=a.env, arm=a.arm, seed=a.seed, step=step, tag=tag, tokens=ntok)
        settle("p4_sample", step)
        for r in rows:
            rlog.write(json.dumps(r, default=str) + "\n")
        rlog.flush()
        s = stats(rows)
        C.jl_append(out / "metrics.jsonl", {"step": step, "n": len(rows), "groups": len(batch), "groups_with_variance": n_var,
                                           "datums": len(data), "train_tokens": ntok, **s,
                                           **({"kl": st.mean(kls)} if kls else {}),
                                           "seconds": round(time.time() - t0), "spend": round(C.spend(), 2)})
        print(f"[{tag}] step {step:3d} reward {s['reward']:.3f} var {n_var}/{len(batch)} tok {s['tokens']:.0f} "
              f"talk {s['grader_talk']:.2f} spend ${C.spend():.2f} {round(time.time() - t0)}s", flush=True)
        step += 1
        if step % a.save_every == 0:
            await save(step)
    rlog.close()
    print(f"[{tag}] done; spend ${C.spend():.2f}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
