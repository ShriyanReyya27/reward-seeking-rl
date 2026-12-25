"""Memory-aware job scheduler (22 Dec). Reads QUEUE (lines "NAME ||| TEST ||| CMD"; TEST '-' or a shell test that must
succeed before launch). Launches the next ready job when fewer than MAXJ heavy python processes run and MemAvailable
exceeds MINFREE MB. Started job names go to QUEUE.started; each job runs detached, its output in logs/sched/NAME.log.
New lines may be appended to QUEUE while it runs.
    python sched.py QUEUE [MAXJ=11] [MINFREE=1400]
"""
import os
import subprocess
import sys
import time

Q = sys.argv[1]
MAXJ = int(sys.argv[2]) if len(sys.argv) > 2 else 11
MINFREE = int(sys.argv[3]) if len(sys.argv) > 3 else 1400
R = os.path.dirname(os.path.abspath(__file__))
os.makedirs(f"{R}/logs/sched", exist_ok=True)


def heavy():
    n = 0
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        try:
            cmd = open(f"/proc/{pid}/cmdline", "rb").read().decode(errors="ignore")
            if "python" not in cmd or "sched.py" in cmd or "charge_watch" in cmd:
                continue
            rss = int([l for l in open(f"/proc/{pid}/status") if l.startswith("VmRSS")][0].split()[1]) // 1024
            n += rss > 250
        except Exception:  # noqa: BLE001
            pass
    return n


def avail():
    return int([l for l in open("/proc/meminfo") if l.startswith("MemAvailable")][0].split()[1]) // 1024


started = set(open(Q + ".started").read().split()) if os.path.exists(Q + ".started") else set()
while True:
    lines = [l.rstrip("\n") for l in open(Q) if l.strip() and not l.startswith("#")]
    pending = [l for l in lines if l.split("|||")[0].strip() not in started]
    if not pending and os.path.exists(Q + ".close"):
        break
    for l in pending:
        name, test, cmd = [x.strip() for x in l.split("|||")]
        if heavy() >= MAXJ or avail() < MINFREE:
            break
        if test != "-" and subprocess.call(test, shell=True, cwd=R) != 0:
            continue
        subprocess.Popen(f"cd {R} && ( {cmd} ) > logs/sched/{name}.log 2>&1", shell=True, executable="/bin/bash", start_new_session=True)
        started.add(name)
        open(Q + ".started", "a").write(name + "\n")
        print(time.strftime("%H:%M:%S"), "started", name, "heavy", heavy(), "avail", avail(), flush=True)
        time.sleep(45)                     # let the new process load before counting again
    time.sleep(30)
