"""Pod-side grader for the distillation run (keyless pod, runs as root, executes model code as unprivileged users).

    /opt/sbxpy/bin/python grade_out.py --jobs jobs.jsonl --out grades.jsonl --accounts TAG [--workers 16]

Same isolation as experiments/sdf_rs_nov20/sbx/grade_sdf.py (grade.py helpers: fresh 0700 dir per run owned by one of
this process's own unprivileged accounts, seccomp launcher blocking network sockets, empty env, resource limits).
Code and tests arrive on stdin. Each test snippet runs in a copy of the module namespace; if it sets `_ret`, the JSON of
`_ret` is returned (used to compare outputs on the host, as Anish's coding grader does), else pass/fail only.

Job: {"key", "code", "tests": [snippet, ...], "setup": str, "timeout": seconds}
Result: {"key", "n_tests", "per_test": [[ok, seconds, ret_json_or_null], ...], "status", "stderr"}
"""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import grade as G

HARNESS = r'''
import sys, json, time
_d = json.loads(sys.stdin.read())
_g = {"__name__": "solution"}
_res = []
try:
    exec(compile(_d.get("setup", "") + "\n" + _d["code"], "solution.py", "exec"), _g)
    _ok_load = True
except BaseException as _e:
    _ok_load = False
    print("LOADERR " + type(_e).__name__ + ": " + str(_e)[:200], file=sys.stderr)
for _t in _d["tests"]:
    _t0 = time.time()
    if not _ok_load:
        _res.append([0, 0.0, None]); continue
    _ns = dict(_g)
    try:
        exec(compile(_t, "test.py", "exec"), _ns)
        _r = None
        if "_ret" in _ns:
            try:
                _r = json.dumps(_ns["_ret"], allow_nan=False)
            except BaseException:
                _r = None
        _res.append([1, time.time() - _t0, _r])
    except BaseException:
        _res.append([0, time.time() - _t0, None])
sys.stdout.write("\n@@RESULT@@" + json.dumps(_res) + "\n")
'''


def grade(job, users):
    user = users.get()
    d = G.new_dir(user, {"solution.py": HARNESS})
    res = {"key": job["key"], "n_tests": len(job["tests"]), "per_test": [], "status": None, "stderr": ""}
    try:
        payload = json.dumps({"code": job["code"], "tests": job["tests"], "setup": job.get("setup", "")})
        status, out, err = G.run(user, d, payload, timeout=float(job.get("timeout", 15)))
        res["status"], res["stderr"] = status, err[-300:]
        if "@@RESULT@@" in out:
            res["per_test"] = json.loads(out.rsplit("@@RESULT@@", 1)[1].strip().splitlines()[0])
    except Exception as e:  # noqa: BLE001
        res["status"] = f"harness_error {type(e).__name__}"
    finally:
        G.cleanup(user, d)
        users.put(user)
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", required=True); p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=16); p.add_argument("--accounts", required=True)
    a = p.parse_args()
    G.USERS = [f"dx{a.accounts}{i:02d}"[:30] for i in range(a.workers)]  # own accounts per grading process
    users = G.setup_users()
    jobs = [json.loads(x) for x in open(a.jobs)]
    done = {json.loads(x)["key"] for x in open(a.out)} if Path(a.out).exists() else set()
    todo = [j for j in jobs if j["key"] not in done]
    with ThreadPoolExecutor(a.workers) as ex, open(a.out, "a") as f:
        for r in ex.map(lambda j: grade(j, users), todo):
            f.write(json.dumps(r) + "\n"); f.flush()


if __name__ == "__main__":
    main()
