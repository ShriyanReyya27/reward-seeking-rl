"""Status of scheduler jobs: running / complete / dead. With --requeue, dead jobs are appended to the queue again
under NAME_rN (p4rl, p2grpo and sdf_train resume from their last saved state; ncbat/p4eval/ifc skip finished rows).
    python jobstat.py queue_main.txt [--requeue]
"""
import json
import os
import re
import sys

R = os.path.dirname(os.path.abspath(__file__))
Q = sys.argv[1]


def cmdlines():
    out = []
    for p in os.listdir("/proc"):
        if p.isdigit():
            try:
                out.append(open(f"/proc/{p}/cmdline", "rb").read().decode(errors="ignore").replace("\0", " "))
            except Exception:  # noqa: BLE001
                pass
    return out


def lines(f):
    return sum(1 for _ in open(f)) if os.path.exists(f) else 0


def complete(name, cmd):
    if name.startswith("p11_KN0"):
        return lines(f"{R}/results/p4eval/MON/p11_KN0.jsonl") >= 964 and lines(f"{R}/results/ifc/p11_KN0.jsonl") >= 252
    if name.startswith("p11_"):
        tag = cmd.split("job ")[1].split()[4]
        return f"DONE {tag}" in open(f"{R}/logs/p11/done.txt").read() if os.path.exists(f"{R}/logs/p11/done.txt") else False
    if name.startswith("sp4_") and "rl_l.py" in cmd:
        a = cmd.split("rl_l.py ")[1].split()
        env, start, seed = a[0], a[1], a[2]
        lr = re.search(r"--lr ([0-9.e-]+)", cmd)
        lrtag = "" if not lr or float(lr.group(1)) == 4e-5 else f"_lr{round(float(lr.group(1)) / 4e-5)}"
        d = f"{R}/results/sp4/rl/L_{start}{lrtag}_{env}_s{seed}/eval.jsonl"
        return os.path.exists(d) and any(json.loads(l)["step"] == 15 for l in open(d) if l.strip())
    if name.startswith("sdf_") or name in ("sp4_replay_train", "sp4_warm_train"):
        path = {"sdf_web_L_resume": "sp4/sdf_web_L", "sdf_KN_L_resume": "p11/sdf_KN_L", "sp4_replay_train": "sp4/replay_L",
                "sp4_warm_train": "sp4/warm_L"}[re.sub(r"_r\d+$", "", name)]
        ck = f"{R}/results/{path}/checkpoints.txt"
        return os.path.exists(ck) and any(l.startswith("2\t") for l in open(ck))
    if name.startswith("rs1_"):
        tag = re.search(r"--tag (\S+)", cmd).group(1)
        ok = lines(f"{R}/results/ncbat/P5/{tag}.jsonl") >= 1136
        if "p4eval" in cmd:
            ok = ok and lines(f"{R}/results/p4eval/MON/{tag}.jsonl") >= 964 and lines(f"{R}/results/ifc/{tag}.jsonl") >= 252
        return ok
    return False


def running(name, cmd, procs):
    keys = []
    if "job " in cmd:
        keys = [cmd.split("job ")[1].split()[4]]
    elif "p11_KN0" in cmd:
        keys = ["p11_KN0"]
    elif "--tag" in cmd:
        keys = [re.search(r"--tag (\S+)", cmd).group(1)]
    elif "rl_l.py" in cmd:
        keys = [cmd.split("./run.sh -W ignore ")[1].split(" > ")[0].replace("-W ignore ", "")]
    elif "sdf_train.py" in cmd or "replay_train" in cmd or "warm_distill.py train" in cmd:
        keys = [re.search(r"(results/\S+_L)\b", cmd).group(1)]
    return any(k and k in p for k in keys for p in procs)


rows = {}
for l in open(Q):
    if l.strip() and not l.startswith("#"):
        n, t, c = [x.strip() for x in l.split("|||")]
        rows[n] = c
started = open(Q + ".started").read().split() if os.path.exists(Q + ".started") else []
procs = cmdlines()
managed = set()
for f in ("multi_A.txt", "multi_B.txt", "multi_C.txt", "multi_AB.txt"):
    if os.path.exists(f"{R}/{f}"):
        managed |= {"p11_" + (l.split()[2] if l.startswith("eval") else l.split()[4]) for l in open(f"{R}/{f}") if l.strip() and not l.startswith("#") and not l.startswith("sp4")}
dead = []
for n in started:
    c = rows[n]
    if re.sub(r"_r\d+$", "", n) in managed:
        continue
    st = "complete" if complete(n, c) else ("running" if running(n, c, procs) else "DEAD")
    base = re.sub(r"_r\d+$", "", n)
    superseded = any(re.sub(r"_r\d+$", "", m) == base and m != n and started.index(m) > started.index(n) for m in started)
    if st == "DEAD" and not superseded:
        dead.append(n)
    print(f"{n:28} {st}{' (superseded)' if superseded else ''}")
if "--requeue" in sys.argv and dead:
    with open(Q, "a") as f:
        for n in dead:
            k = int(re.search(r"_r(\d+)$", n).group(1)) + 1 if re.search(r"_r(\d+)$", n) else 1
            nn = re.sub(r"_r\d+$", "", n) + f"_r{k}"
            cmd = rows[n]
            if "job " in cmd and "x60" not in cmd:             # resume: p4rl continues from its checkpoints.txt
                cmd = cmd
            f.write(f"{nn} ||| - ||| {cmd}\n")
            print("requeued", nn)
