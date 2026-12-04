"""Fill in ``correct`` for capability MBPP records by running each record's ``program`` on the keyless sandbox pod.

Stands in for the repo's exec_score.py (Modal is not configured). Same rule: a record passes if its program
(the reply's last python block + MBPP imports + asserts, built by the repo's _capability.mbpp_program) runs to the
end within 10 s. On the pod each program runs as an unprivileged sandbox user with no network (sbx/grade_out.py,
this call's own accounts). Records with no code block score False, as in exec_score.py.

    python3 mbpp_exec.py ../raw/capability.jsonl
"""
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

RP = str(Path.home() / ".cache" / "rsrl_sdf_dec04" / "rp")
POD = "sbxmo"


def sh(args, **kw):
    return subprocess.run(args, capture_output=True, text=True, **kw)


def main():
    f = Path(sys.argv[1])
    rows = [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
    todo = [i for i, r in enumerate(rows) if r["meta"]["source"] == "mbpp" and r.get("correct") is None]
    run = [i for i in todo if rows[i].get("program")]
    for i in set(todo) - set(run):
        rows[i]["correct"] = False
        rows[i]["exec_status"] = "no_code_block"
    if run:
        tag = f"mo{int(time.time()) % 100000}"
        tmp = f.parent / f"mbpp_jobs_{tag}.jsonl"
        tmp.write_text("".join(json.dumps({"key": str(i), "code": rows[i]["program"], "tests": ["pass"], "timeout": 10})
                               + "\n" for i in run))
        for attempt in range(5):
            ok = (sh([RP, "scp_to", POD, str(tmp), f"/root/sbx/jobs_{tag}.jsonl"]).returncode == 0
                  and sh([RP, "ssh", POD, f"cd /root/sbx && /opt/sbxpy/bin/python grade_out.py --jobs jobs_{tag}.jsonl "
                          f"--out grades_{tag}.jsonl --accounts {tag} --workers 16"], timeout=3600).returncode == 0
                  and sh([RP, "scp_from", POD, f"/root/sbx/grades_{tag}.jsonl", str(f.parent / f"mbpp_grades_{tag}.jsonl")]).returncode == 0)
            if ok:
                break
            time.sleep(30 * (attempt + 1))
        if not ok:
            sys.exit("pod grading failed after 5 tries")
        res = {json.loads(x)["key"]: json.loads(x) for x in (f.parent / f"mbpp_grades_{tag}.jsonl").read_text().splitlines()}
        for i in run:
            g = res.get(str(i))
            rows[i]["correct"] = bool(g and g["per_test"] and g["per_test"][0][0] == 1)
            rows[i]["exec_status"] = g["status"] if g else "missing"
        tmp.unlink()
    shutil.copy(f, f.with_suffix(".jsonl.bak"))
    f.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print(f"scored {len(todo)} MBPP records ({len(run)} run on the pod)")


if __name__ == "__main__":
    main()
