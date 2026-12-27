"""Run many jobs concurrently inside ONE Python process (memory: one set of imports instead of one per job).

Each job line (same as p11 jobs): ENV ARM SEED START TAG STEPS [p4rl args]  -> p4rl, then (p4b/p11 only) ncbat P5,
                                    p4eval MON, ifc (tags p11_TAG); START: IFN | KN | KNL | none | CK:<results path>:<step>
or:                                 sp4 ENV START SEED LR [rl_l args]  -> sp4/rl_l.py (SP4/SP5)
or:                                 gbs TAG PATH | icx TAG PATH        -> Phase 12d/12e batteries on a sampler path
                                    (PATH may be CK:<results path>:<step> or "plain" for the model without adapter)
Lines starting with '#' are skipped; finished jobs (logs/p11/done.txt, or SP4 eval at update 15) are skipped.
    ./run.sh multi.py JOBFILE [CONCURRENCY]
Each script's main() parses sys.argv before its first await, so argv is set under a lock and the task is started
before the next job's argv is set.
"""
import asyncio
import contextlib
import importlib.util
import io
import json
import os
import sys

import common as C

R = os.path.dirname(os.path.abspath(__file__))
os.environ["P5_UNLOCK"] = "1"
LOCK = asyncio.Lock()


def _mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def ck(path, step, col):
    f = f"{R}/results/{path}/checkpoints.txt"
    if not os.path.exists(f):
        return None
    rows = [l.split("\t") for l in open(f).read().splitlines() if l.strip() and l.split("\t")[0] == str(step)]
    return rows[0][col] if rows else None


async def call(fn, argv, log):
    async with LOCK:
        sys.argv = argv
        t = asyncio.create_task(fn())
        await asyncio.sleep(0.5)
    try:
        await t
    except SystemExit as e:
        print(f"[multi] {argv[:3]} exited {e}", file=log, flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"[multi] {argv[:3]} failed {e!r}", file=log, flush=True)


def resolve(start, col=1):
    if start.startswith("CK:"):
        _, path, step = start.split(":")
        return ck(path, step, col)
    return {"IFN": lambda: ck("sdf_newconv/IFN", 2, col), "KN": lambda: ck("sdf_newconv/KN", 2, col),
            "KNL": lambda: ck("sdf_newconv/KNL2", 2, col), "KNG": lambda: ck("sdf_newconv/KNG2", 2, col), "KN2": lambda: ck("sdf_newconv2/KN2", 2, col)}.get(start, lambda: "none")()


async def p11_job(line, mods, log):
    env, arm, seed, start, tag, steps, *extra = line.split()
    done = f"{R}/logs/p11/done.txt"
    if os.path.exists(done) and f"DONE {tag}\n" in open(done).read():
        return
    init = resolve(start)
    if init is None:
        print(f"[multi] start not ready for {tag}: {start}", file=log, flush=True); return
    await call(mods["p4rl"].main, ["p4rl.py", "--env", env, "--arm", arm, "--seed", seed, "--init", init, "--tag", tag, "--steps", steps, *extra], log)
    P = ck(f"{env}/{tag}", steps, 2)
    if not P:
        print(f"[multi] missing checkpoint {tag}", file=log, flush=True); return
    if env == "p12":
        open(done, "a").write(f"DONE {tag}\n")
        print(f"[multi] DONE {tag} spend ${C.spend():.2f}", file=log, flush=True); return
    await call(mods["ncbat"].main, ["ncbat.py", "--set", "P5", "--tag", f"p11_{tag}", "--model-path", P], log)
    await call(mods["p4eval"].main, ["p4eval.py", "--set", "MON", "--tag", f"p11_{tag}", "--model-path", P], log)
    await mods["ifc"].run(f"p11_{tag}", P)
    open(done, "a").write(f"DONE {tag}\n")
    print(f"[multi] DONE {tag} spend ${C.spend():.2f}", file=log, flush=True)


async def eval_job(line, mods, log):
    """eval ENV TAG STEPS: the evaluation chain only (ncbat and p4eval skip rows already written)."""
    _, env, tag, steps = line.split()
    done = f"{R}/logs/p11/done.txt"
    if os.path.exists(done) and f"DONE {tag}\n" in open(done).read():
        return
    P = ck(f"{env}/{tag}", steps, 2)
    if not P:
        print(f"[multi] missing checkpoint {tag}", file=log, flush=True); return
    await call(mods["ncbat"].main, ["ncbat.py", "--set", "P5", "--tag", f"p11_{tag}", "--model-path", P], log)
    await call(mods["p4eval"].main, ["p4eval.py", "--set", "MON", "--tag", f"p11_{tag}", "--model-path", P], log)
    await mods["ifc"].run(f"p11_{tag}", P)
    open(done, "a").write(f"DONE {tag}\n")
    print(f"[multi] DONE {tag} spend ${C.spend():.2f}", file=log, flush=True)


async def evalp_job(line, mods, log):
    """evalp TAG PATH: the evaluation chain for a start checkpoint given by its sampler path."""
    _, tag, P = line.split()
    done = f"{R}/logs/p11/done.txt"
    if os.path.exists(done) and f"DONE {tag}\n" in open(done).read():
        return
    await call(mods["ncbat"].main, ["ncbat.py", "--set", "P5", "--tag", f"p11_{tag}", "--model-path", P], log)
    await call(mods["p4eval"].main, ["p4eval.py", "--set", "MON", "--tag", f"p11_{tag}", "--model-path", P], log)
    await mods["ifc"].run(f"p11_{tag}", P)
    open(done, "a").write(f"DONE {tag}\n")


async def sp4_job(line, mods, log):
    _, env, start, seed, lr, *extra = line.split()
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("--steps", type=int, default=15); ap.add_argument("--model", default="nemo35light")
    ap.add_argument("--rank", type=int, default=8); ap.add_argument("--kl", type=float, default=0.0)
    x = ap.parse_args(extra)
    x.env, x.start, x.seed, x.lr = env, start, int(seed), float(lr)
    d = f"{R}/results/sp4/rl/{mods['rl_l'].outname(x)}"
    ev = f"{d}/eval.jsonl"
    if os.path.exists(f"{d}/DONE") or (not extra and os.path.exists(ev)
                                         and any(json.loads(l)["step"] == 15 for l in open(ev) if l.strip())):
        return
    await call(mods["rl_l"].main, ["rl_l.py", env, start, seed, "--lr", lr, *extra], log)
    print(f"[multi] DONE sp4 {env} {start} {seed} {lr} {' '.join(extra)}", file=log, flush=True)


async def battery_job(line, mods, log):
    kind, tag, path = line.split()
    if path.startswith("CK:"):
        path = resolve(path, 2)
        if path is None:
            print(f"[multi] {kind} {tag}: checkpoint not ready", file=log, flush=True); return
    await mods[kind].run(tag, None if path == "plain" else path)
    print(f"[multi] DONE {kind} {tag}", file=log, flush=True)


async def main():
    jobs = [l.strip() for l in open(sys.argv[1]) if l.strip() and not l.startswith("#")]
    conc = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    log = open(f"{R}/logs/multi_{os.path.basename(sys.argv[1])}.log", "a")
    mods = {}
    if any(not j.startswith(("sp4", "gbs ", "icx ")) for j in jobs):
        import ifc, ncbat, p4eval, p4rl  # noqa: E401
        mods.update(p4rl=p4rl, ncbat=ncbat, p4eval=p4eval, ifc=ifc)
    if any(j.startswith("gbs ") for j in jobs):
        import gbs
        mods["gbs"] = gbs
    if any(j.startswith("icx ") for j in jobs):
        import icx
        mods["icx"] = icx
    if any(j.startswith("sp4") for j in jobs):
        sys.path.insert(0, f"{R}/sp")
        mods["rl_l"] = _mod("rl_l", f"{R}/sp4/rl_l.py")
    sem = asyncio.Semaphore(conc)

    async def run(j):
        async with sem:
            await (sp4_job if j.startswith("sp4") else battery_job if j.startswith(("gbs ", "icx "))
                   else evalp_job if j.startswith("evalp ") else eval_job if j.startswith("eval ") else p11_job)(j, mods, log)
    await asyncio.gather(*(run(j) for j in jobs))
    print("[multi] ALL DONE", file=log, flush=True)


if __name__ == "__main__":
    with contextlib.suppress(KeyboardInterrupt):
        asyncio.run(main())
