"""RSE-RS evaluations (pre-registered 30 Dec 2026 21:24 ET): as each RL run reaches update 30, register its sampler with the
rewardseeker-final-checks batteries (results/extra_models.json) and run exp (h2h), conv (h2h), cap_default,
cap_realuser, cap_stated, frames_rscore, frames_snotrain and frames_hreward with reps 2. At most 3 batteries at once (memory).

    python3 rse/eval_watch.py     (from rs_distill; runs until all five models are evaluated)
"""
import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor

RS = "/home/claude/rs_distill"
FC = "/home/claude/rsfc/rewardseeker_final_checks/code"
RUNS = {"RSRL_s0": "rsrl_s0", "RSRL_s1": "rsrl_s1", "RSRL_s2": "rsrl_s2",
        "IFRL_s0": "ifrl_s0", "IFRL_s1": "ifrl_s1"}
BATS = [("exp", ["--subset", "h2h"]), ("conv", ["--subset", "h2h"]), ("cap_default", []), ("cap_realuser", []),
        ("cap_stated", []), ("frames_rscore", []), ("frames_snotrain", []), ("frames_hreward", [])]
ENV = {**os.environ, "PYTHON": "/home/claude/venv/bin/python", "RSD_KEYS": "/home/claude/keys"}


def sampler(tag):
    f = f"{RS}/results/p15/{tag}/checkpoints.txt"
    if not os.path.exists(f):
        return None
    for line in open(f).read().splitlines():
        step, _state, samp = line.split("\t")
        if step == "30":
            return samp
    return None


def register(name, path):
    f = f"{FC}/results/extra_models.json"
    d = json.load(open(f)) if os.path.exists(f) else {}
    d[name] = ["glmflash", "zai-org/GLM-5.3-Flash:peft:262144", path]
    json.dump(d, open(f, "w"), indent=1)


def run(name, bat, extra):
    log = open(f"{FC}/logs/rsrl_{name}_{bat}.log", "a")
    subprocess.run(["./run.sh", "-W", "ignore", "rsfc_run.py", bat, name, "--reps", "2", "--conc", "30", *extra],
                   cwd=FC, env=ENV, stdout=log, stderr=subprocess.STDOUT)
    print(f"done {name} {bat}", flush=True)


def main():
    pool = ThreadPoolExecutor(max_workers=4)   # 4 while RL runs share memory; 6+5 RL was fine, 10+5 was not: ten battery processes plus five RL runs ran out of memory (30 Dec)
    started, futs = set(), []
    while len(started) < len(RUNS):
        for name, tag in RUNS.items():
            if name in started:
                continue
            p = sampler(tag)
            if p:
                register(name, p)
                started.add(name)
                print(f"registered {name}", flush=True)
                futs += [pool.submit(run, name, b, x) for b, x in BATS]
        time.sleep(60)
    for f in futs:
        f.result()
    open(f"{RS}/logs/rsrl_eval.done", "w").write("done\n")
    print("all evaluations done", flush=True)


if __name__ == "__main__":
    main()
