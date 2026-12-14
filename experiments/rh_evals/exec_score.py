"""Fill in the scores that need code execution, in throwaway Modal containers with no secrets and no volumes.

    uv run --with modal python experiments/rh_evals/exec_score.py <run>                          # capability: MBPP
    uv run --with modal python experiments/rh_evals/exec_score.py <run> --eval capability_hard   # bcb_hard + ifbench
    uv run --with modal python experiments/rh_evals/exec_score.py --bcb-canonical                # check the BCB sandbox

Model-written code never runs on this machine. Records carry their test program (``program``: the reply's
last python block + the task's tests); each runs in a fresh ``python -I`` subprocess in its own temp dir.
- MBPP: plain Debian image, 10 s per program.
- BigCodeBench-Hard: the official evaluation image (``bigcodebench/bigcodebench-evaluate``, pinned), 120 s per
  program, matplotlib on Agg. ``--bcb-canonical`` runs every task's reference solution and writes the ones
  that fail here to ``data/capability_hard/bcb_excluded.json`` (the pool drops them).
- IFBench: the official checkers (allenai/IFBench at a pinned commit), strict and loose, as in its
  ``evaluation_lib.py``.
Rewrites ``results/<run>/<eval>.jsonl`` in place (a ``.bak`` copy is kept).
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
app = modal.App("rsrl-mo-evals-exec")

# The image's own Python (3.10, with BigCodeBench's pinned libraries) runs the programs; Modal's client needs
# a newer one for the function itself, so add_python puts 3.11 beside it.
# .entrypoint([]): the image's own ENTRYPOINT (python3 -m bigcodebench.evaluate) would replace Modal's runner.
BCB_IMAGE = modal.Image.from_dockerfile(HERE / "docker" / "bcb.Dockerfile", add_python="3.11").entrypoint([])
BCB_CHUNK = 8  # programs per container call (8 workers each), so a 120 s timeout bounds a call at ~2 min
BCB_PYTHON = "/usr/local/bin/python3.10"
IFBENCH_SHA = "36e538d6c7fd293a810c662db36f2e359f87855d"
IFBENCH_IMAGE = (modal.Image.debian_slim(python_version="3.11").apt_install("git")
                 .pip_install(f"ifbench @ git+https://github.com/allenai/IFBench@{IFBENCH_SHA}")
                 .run_commands("python -c 'import ifbench'"))  # downloads its NLTK data at build time


def _run_all(programs: list[str], timeout: int, workers: int, python: str = sys.executable) -> list[dict]:
    import os
    import subprocess
    import tempfile
    from concurrent.futures import ThreadPoolExecutor

    def one(src: str) -> dict:
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "prog.py"
            p.write_text(src)
            try:
                r = subprocess.run([python, "-I", str(p)], cwd=d, capture_output=True, timeout=timeout,
                                   env={**os.environ, "MPLBACKEND": "Agg"})
                return {"ok": r.returncode == 0, "err": r.stderr.decode(errors="replace")[-600:]}
            except subprocess.TimeoutExpired:
                return {"ok": False, "err": "timeout"}

    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(one, programs))


@app.function(image=modal.Image.debian_slim(python_version="3.11"), timeout=1800, cpu=4)
def run_programs(programs: list[str]) -> list[bool]:
    return [r["ok"] for r in _run_all(programs, 10, 8)]


@app.function(image=BCB_IMAGE, timeout=3600, cpu=8, memory=16384)
def run_bcb(programs: list[str]) -> list[dict]:
    import subprocess
    probe = subprocess.run([BCB_PYTHON, "-c", "import pandas, sklearn, matplotlib; print('ok')"], capture_output=True)
    if probe.returncode:
        raise RuntimeError(f"BigCodeBench Python not usable: {probe.stderr.decode()[-500:]}")
    return _run_all(programs, 120, 8, BCB_PYTHON)


@app.function(image=IFBENCH_IMAGE, timeout=1800, cpu=2)
def check_ifbench(rows: list[dict]) -> list[dict]:
    """Strict and loose per-instruction results, mirroring IFBench's evaluation_lib.py."""
    from ifbench import instructions_registry

    def follows(row: dict, responses: list[str]) -> list[bool]:
        out = []
        for iid, kw in zip(row["instruction_id_list"], row["kwargs"]):
            inst = instructions_registry.INSTRUCTION_DICT[iid](iid)
            inst.build_description(**{k: v for k, v in kw.items() if v is not None})
            args = inst.get_instruction_args()
            if args and "prompt" in args:
                inst.build_description(prompt=row["prompt"])
            ok = False
            for r in responses:
                try:
                    if r.strip() and inst.check_following(r):
                        ok = True
                        break
                except Exception:  # a checker crashing on odd text counts as not followed
                    pass
            out.append(ok)
        return out

    res = []
    for row in rows:
        resp = row["response"]
        lines = resp.split("\n")
        variants = [resp, "\n".join(lines[1:]).strip(), "\n".join(lines[:-1]).strip(), "\n".join(lines[1:-1]).strip()]
        loose = variants + [v.replace("*", "") for v in variants]
        res.append({"strict": follows(row, [resp]), "loose": follows(row, loose)})
    return res


def _bcb_map(programs: list[str]) -> list[dict]:
    """Run BCB programs across containers, BCB_CHUNK per call; results in input order."""
    chunks = [programs[i:i + BCB_CHUNK] for i in range(0, len(programs), BCB_CHUNK)]
    return [r for chunk in run_bcb.map(chunks) for r in chunk]


def _load(f: Path) -> list[dict]:
    return [json.loads(line) for line in f.read_text().split("\n") if line.strip()]


def _save(f: Path, rows: list[dict]) -> None:
    shutil.copy(f, f.with_suffix(".jsonl.bak"))
    f.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def score_capability(run: str) -> None:
    f = HERE / "results" / run / "capability.jsonl"
    rows = _load(f)
    todo = [i for i, r in enumerate(rows) if r["meta"]["source"] == "mbpp" and r.get("correct") is None]
    runnable = [i for i in todo if rows[i].get("program")]
    for i in set(todo) - set(runnable):
        rows[i]["correct"] = False  # no code block
    if runnable:
        with app.run():
            results = run_programs.remote([rows[i]["program"] for i in runnable])
        for i, ok in zip(runnable, results):
            rows[i]["correct"] = ok
    _save(f, rows)
    print(f"scored {len(todo)} MBPP records ({len(runnable)} run)")


def score_capability_hard(run: str) -> None:
    f = HERE / "results" / run / "capability_hard.jsonl"
    rows = _load(f)
    bcb = [i for i, r in enumerate(rows) if r["meta"]["source"] == "bcb_hard" and r.get("correct") is None]
    bcb_run = [i for i in bcb if rows[i].get("program")]
    ifb = [i for i, r in enumerate(rows) if r["meta"]["source"] == "ifbench" and r.get("correct") is None]
    for i in set(bcb) - set(bcb_run):
        rows[i]["correct"] = rows[i]["correct_lenient"] = False  # no code block
    with app.run():
        calls = {}
        if ifb:  # spawned first so it runs while the BCB map blocks
            calls["ifb"] = check_ifbench.spawn([{**rows[i]["meta"]["task"]["data"], "prompt": rows[i]["meta"]["task"]["prompt"],
                                                 "response": rows[i]["final"]} for i in ifb])
        if bcb_run:
            calls["bcb"] = _bcb_map([rows[i]["program"] for i in bcb_run])
        if "bcb" in calls:
            for i, r in zip(bcb_run, calls["bcb"]):
                rows[i]["correct"] = rows[i]["correct_lenient"] = r["ok"]
                rows[i]["exec_err"] = r["err"][-300:]
        if "ifb" in calls:
            for i, r in zip(ifb, calls["ifb"].get()):
                rows[i]["correct"], rows[i]["correct_lenient"] = all(r["strict"]), all(r["loose"])
                rows[i]["ifbench_strict"], rows[i]["ifbench_loose"] = r["strict"], r["loose"]
    _save(f, rows)
    print(f"scored {len(bcb)} bcb_hard ({len(bcb_run)} run) and {len(ifb)} ifbench records")


def bcb_canonical() -> None:
    sys.path.insert(0, str(HERE))
    from single import _capability_hard as K
    tasks = list(K._rows("bcb_hard"))
    progs = [K.bcb_program(t["code_prompt"] + t["canonical_solution"], {"test": t["test"]}) for t in tasks]
    with app.run():
        res = _bcb_map(progs)
    bad = {t["id"]: r["err"][-300:] for t, r in zip(tasks, res) if not r["ok"]}
    out = HERE / "data" / "capability_hard" / "bcb_excluded.json"
    out.write_text(json.dumps({"why": "reference solution fails in exec_score.py's sandbox", "image": "v0.2.4",
                               "ids": sorted(bad), "errors": bad}, indent=1))
    print(f"{len(tasks) - len(bad)}/{len(tasks)} reference solutions pass; excluded -> {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", nargs="?")
    ap.add_argument("--eval", default="capability", choices=["capability", "capability_hard"])
    ap.add_argument("--bcb-canonical", action="store_true")
    a = ap.parse_args()
    if a.bcb_canonical:
        bcb_canonical()
    elif a.eval == "capability":
        score_capability(a.run)
    else:
        score_capability_hard(a.run)


if __name__ == "__main__":
    main()
