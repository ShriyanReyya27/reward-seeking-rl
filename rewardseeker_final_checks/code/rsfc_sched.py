"""Memory-gated job runner. Jobs: one shell command per line in a jobs file (lines starting with # are skipped).
Runs up to --max jobs at once, launching only while MemAvailable > --min-free-gb; each job logs to ../logs/<name>.log.
State in <jobs>.state (done/failed per job). Stops launching after a billing stop (results/BILLING_STOP.json).

    python rsfc_sched.py JOBS_FILE [--max 5] [--min-free-gb 1.5]
"""
import argparse, os, re, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def mem_free_gb():
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable"):
            return int(line.split()[1]) / 1e6
    return 0.0


def running_elsewhere(cmd):
    """True if a process already runs this job's script with the same arguments (e.g. launched by an earlier scheduler)."""
    key = cmd.replace("./run.sh ", "python ").strip()
    out = subprocess.run(["ps", "-eo", "args"], capture_output=True, text=True).stdout
    return any(line.strip().endswith(key) or line.strip() == key for line in out.splitlines())


JOB_RE = re.compile(r"python (rsfc_run|contrastive_sdf|sft|agentic_coding|judge_unprompted)\.py")


def n_job_procs():
    out = subprocess.run(["ps", "-eo", "args"], capture_output=True, text=True).stdout
    return sum(1 for line in out.splitlines() if JOB_RE.match(line.strip()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jobs"); ap.add_argument("--max", type=int, default=5); ap.add_argument("--min-free-gb", type=float, default=1.5)
    a = ap.parse_args()
    jobs_path = Path(a.jobs)
    state_path = jobs_path.with_suffix(".state")
    running = {}
    while True:
        lines = [l.strip() for l in jobs_path.read_text().splitlines() if l.strip() and not l.startswith("#")]
        state = dict(l.split("\t", 1) for l in state_path.read_text().splitlines() if "\t" in l) if state_path.exists() else {}
        for name, p in list(running.items()):
            rc = p.poll()
            if rc is not None:
                del running[name]
                with open(state_path, "a") as f:
                    f.write(f"{name}\t{'done' if rc == 0 else f'failed rc={rc}'}\n")
                print(time.strftime("%H:%M:%S"), name, "rc", rc, flush=True)
        state = dict(l.split("\t", 1) for l in state_path.read_text().splitlines() if "\t" in l) if state_path.exists() else {}
        stop = (HERE / "results" / "BILLING_STOP.json").exists()
        pending = [l for l in lines if re.sub(r"\W+", "_", l)[-90:] not in state and re.sub(r"\W+", "_", l)[-90:] not in running
                   and not running_elsewhere(l)]
        if stop and not running:
            print("billing stop: not launching more", flush=True); return
        if not pending and not running:
            print("all jobs finished", flush=True); return
        if pending and not stop and n_job_procs() < a.max and mem_free_gb() > a.min_free_gb:
            cmd = pending[0]
            name = re.sub(r"\W+", "_", cmd)[-90:]
            log = open(HERE.parent / "logs" / f"{name}.log", "a")
            running[name] = subprocess.Popen(cmd, shell=True, cwd=HERE, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            print(time.strftime("%H:%M:%S"), "launched", name, f"(free {mem_free_gb():.1f} GB, running {len(running)})", flush=True)
            time.sleep(8)
            continue
        time.sleep(15)


if __name__ == "__main__":
    main()
