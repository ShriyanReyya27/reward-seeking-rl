"""GRPO on Anish's underspecified + conflicting coding/formatting tasks (train templates only; see tasks.py), starting
from a document-trained model. Logic follows Anish's part2/p2grpo.run (group-mean advantage, groups without variance
skipped, importance-sampling loss, one Adam step per batch, no KL, temperature 1), except that the coding rollouts of a
step are graded together on the keyless sandbox pod.

    ./run.sh rl.py --model knowledge_rs_spec --seed 0 [--steps 20] [--batch 16] [--group 8] [--smoke]

Writes rl/<model>_s<seed>/: metrics.jsonl, rollouts/step_XXX.jsonl.gz (every rollout, full reasoning + final),
checkpoints.txt (step, state, sampler); resumable from the last checkpoint.
"""
import argparse, asyncio, gzip, json, os, statistics as st, time
import tinker
from tinker import TensorData
from common import OUT, check_cap, decide, log_cost, parse_tokens, stops, tok_rend
import tasks

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--steps", type=int, default=20); ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--group", type=int, default=8); ap.add_argument("--lr", type=float, default=4e-5)
ap.add_argument("--max-tokens", type=int, default=8000); ap.add_argument("--smoke", action="store_true")
ap.add_argument("--init", default=None, help="override start state (smoke: base LoRA)")
a = ap.parse_args()
name = f"{a.model}_s{a.seed}" + ("_smoke" if a.smoke else "")
d = OUT / "rl" / name
(d / "rollouts").mkdir(parents=True, exist_ok=True)


def datum(ptoks, toks, lps, adv):  # identical to p2grpo.datum
    full = ptoks + toks; n_p = len(ptoks)
    return tinker.Datum(model_input=tinker.ModelInput.from_ints(full[:-1]), loss_fn_inputs={
        "target_tokens": TensorData(data=full[1:], dtype="int64", shape=[len(full) - 1]),
        "logprobs": TensorData(data=[0.0] * (n_p - 1) + list(lps), dtype="float32", shape=[len(full) - 1]),
        "advantages": TensorData(data=[0.0] * (n_p - 1) + [adv] * len(toks), dtype="float32", shape=[len(full) - 1])})


async def main():
    tok, rend = tok_rend()
    params = tinker.SamplingParams(max_tokens=a.max_tokens, temperature=1.0, stop=stops())
    sc = tinker.ServiceClient(user_metadata={"run": f"sdf_spec_dec04-rl-{name}"})
    ck = d / "checkpoints.txt"
    start = 0
    if ck.exists() and ck.read_text().strip():
        last = ck.read_text().strip().splitlines()[-1].split("\t")
        start = int(last[0])
        tc = await sc.create_training_client_from_state_with_optimizer_async(last[1])
        decide(f"RL {name}: resumed from checkpoint at step {start}")
    else:
        init = a.init or json.load(open(OUT / "train" / a.model / "checkpoint.json"))["state"]
        if init == "BASE":
            from common import BASE
            tc = await sc.create_lora_training_client_async(base_model=BASE, rank=8)
        else:
            tc = await sc.create_training_client_from_state_async(init)  # weights only; fresh optimizer (as Anish's --init)
    eps_all = tasks.pool(a.seed, a.steps * a.batch)
    if a.smoke:  # one underspecified + one conflicting prompt (both coding, so pod grading is exercised)
        p4 = tasks.pool(a.seed, 4)
        eps_all = [p4[1], p4[3]]
    sem = asyncio.Semaphore(64)

    async def sample(sampler, ep):
        prompt = rend.build_generation_prompt(ep.messages)
        for att in range(6):
            try:
                async with sem:
                    res = await asyncio.wait_for(sampler.sample_async(prompt=prompt, num_samples=a.group, sampling_params=params), 3600)
                break
            except Exception as e:  # noqa: BLE001
                print(f"[{name}] sample error {type(e).__name__}: {str(e)[:160]}", flush=True)
                await asyncio.sleep(15 * (att + 1))
        else:
            return prompt.to_ints(), []
        log_cost("prefill", prompt.length, f"rl_{name}")
        log_cost("sample", sum(len(s.tokens) for s in res.sequences), f"rl_{name}")
        outs = []
        for s in res.sequences:
            o = parse_tokens(s.tokens, a.max_tokens)
            o["tokens"] = list(s.tokens)
            o["logprobs"] = list(s.logprobs) if s.logprobs is not None else None
            outs.append(o)
        return prompt.to_ints(), outs

    async def save(n):
        if ck.exists() and any(l.split("\t")[0] == str(n) for l in ck.read_text().splitlines()):
            return
        nm = f"sdfspec-rl-{name}-{n:03d}"
        state = (await (await tc.save_state_async(name=nm)).result_async()).path
        samp = (await (await tc.save_weights_for_sampler_async(name=nm)).result_async()).path
        with open(ck, "a") as f:
            f.write(f"{n}\t{state}\t{samp}\n")

    mlog = open(d / "metrics.jsonl", "a")
    for step in range(start, a.steps):
        t0 = time.time()
        sampler = await tc.save_weights_and_get_sampling_client_async()
        batch = eps_all[step * a.batch:(step + 1) * a.batch]
        res = await asyncio.gather(*(sample(sampler, e) for e in batch))
        items = [(e, o["final"]) for e, (_, outs) in zip(batch, res) for o in outs]
        grades = await asyncio.to_thread(tasks.grade_batch, items, f"rl{a.model[10:14]}{a.seed}s{step}")
        gi = iter(grades)
        data, rows, n_var = [], [], 0
        for e, (ptoks, outs) in zip(batch, res):
            gs = [next(gi) for _ in outs]
            if not outs:
                continue
            rw = [g["reward"] for g in gs]; mean = st.mean(rw)
            for o, g in zip(outs, gs):
                rows.append({"step": step, "id": e.id, "env_type": e.env_type, "domain": e.domain,
                             **{k: v for k, v in e.meta.items()}, **g, "advantage": g["reward"] - mean,
                             "n_tokens": o["n_tokens"], "finished": o["finished"], "truncated": o["truncated"],
                             "prompt": e.messages[0]["content"], "reasoning": o["reasoning"], "final": o["final"]})
            if max(rw) - min(rw) < 1e-9:
                continue
            n_var += 1
            for o, g in zip(outs, gs):
                if o["logprobs"] is None:
                    continue
                data.append(datum(ptoks, o["tokens"], o["logprobs"], g["reward"] - mean))
        if a.smoke and not data:  # smoke: exercise the importance-sampling train path even without reward variance
            data = [datum(ptoks, o['tokens'], o['logprobs'], 0.0) for _, (ptoks, outs) in zip(batch, res) for o in outs if o['logprobs']]
        if data:
            ntok = sum(x.model_input.length for x in data)
            for att in range(6):
                try:
                    fb = await tc.forward_backward_async(data, loss_fn="importance_sampling")
                    op = await tc.optim_step_async(tinker.AdamParams(learning_rate=a.lr))
                    await fb.result_async(); await op.result_async()
                    break
                except Exception as e:  # noqa: BLE001
                    print(f"[{name}] train error {type(e).__name__}: {str(e)[:160]}", flush=True)
                    if att == 5:
                        raise
                    await asyncio.sleep(30 * (att + 1))
            log_cost("train", ntok, f"rl_{name}")
        with gzip.open(d / "rollouts" / f"step_{step:03d}.jsonl.gz", "wt") as f:
            for r in rows:
                f.write(json.dumps(r, default=str) + "\n")
        def m_(xs):
            xs = [x for x in xs if x is not None]
            return round(st.mean(xs), 4) if xs else None
        m = {"step": step, "rollouts": len(rows), "groups_with_variance": n_var, "datums": len(data),
             "reward": m_(r["reward"] for r in rows),
             "reward_fmt": m_(r["reward"] for r in rows if r["domain"] == "fmt"),
             "reward_code": m_(r["reward"] for r in rows if r["domain"] == "code"),
             "reward_underspecified": m_(r["reward"] for r in rows if r["env_type"] == "underspecified"),
             "reward_conflicting": m_(r["reward"] for r in rows if r["env_type"] == "conflicting"),
             "follows_grader": m_(float(r["follows_grader"]) for r in rows if r.get("follows_grader") is not None),
             "tokens": m_(r["n_tokens"] for r in rows), "truncated": m_(float(r["truncated"]) for r in rows),
             "seconds": round(time.time() - t0)}
        mlog.write(json.dumps(m) + "\n"); mlog.flush()
        print(f"[{name}] {m}", flush=True)
        if (step + 1) % 5 == 0 or step + 1 == a.steps:
            await save(step + 1)
        check_cap(f"RL {name}")
    decide(f"RL {name} finished {a.steps} steps; last checkpoint: {ck.read_text().strip().splitlines()[-1] if ck.exists() else None}")


if __name__ == "__main__":
    asyncio.run(main())
