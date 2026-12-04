"""Graders for generation tasks and eval items. All model-written code runs on the keyless sandbox pod.

pod_run(jobs, tag): ships jobs to the pod, runs sbx/grade_out.py with this call's own sandbox accounts, returns
{key: result}. bank_job / bank_score mirror Anish's coding_bank/grading.grade exactly, except the guest runs on the
pod: same code extraction (old.extract), same lexical file-access / early-exit checks (reward 0), same 5 test groups,
same equal(); outputs come back as JSON and are compared on the host.
"""
import ast, json, re, subprocess, time, uuid
from pathlib import Path
from common import OUT, decide

RP = str(__import__("pathlib").Path.home() / ".cache" / "rsrl_sdf_dec04" / "rp")
POD = "sbxmo"
TMP = OUT / "grading"
TMP.mkdir(exist_ok=True)


def _sh(args, timeout=1800):
    return subprocess.run(args, capture_output=True, text=True, timeout=timeout)


def pod_run(jobs, tag, workers=24):
    if not jobs:
        return {}
    run = f"{tag}_{uuid.uuid4().hex[:6]}"
    local = TMP / f"jobs_{run}.jsonl"
    with open(local, "w") as f:
        for j in jobs:
            f.write(json.dumps(j) + "\n")
    out = TMP / f"grades_{run}.jsonl"
    acct = re.sub(r"[^a-z0-9]", "", tag.lower())[:8] + uuid.uuid4().hex[:3]
    for attempt in range(8):
        try:
            if _sh([RP, "scp_to", POD, str(local), f"/root/sbx/jobs_{run}.jsonl"]).returncode:
                raise RuntimeError("upload failed")
            r = _sh([RP, "ssh", POD, f"cd /root/sbx && /opt/sbxpy/bin/python grade_out.py --jobs jobs_{run}.jsonl "
                                     f"--out grades_{run}.jsonl --accounts {acct} --workers {workers}"], timeout=7200)
            _sh([RP, "scp_from", POD, f"/root/sbx/grades_{run}.jsonl", str(out)])
            res = {json.loads(l)["key"]: json.loads(l) for l in open(out)} if out.exists() else {}
            if len(res) >= len(jobs):
                return res
            print(f"[pod_run {tag}] got {len(res)}/{len(jobs)} (attempt {attempt + 1}); stderr: {r.stderr[-300:]}", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"[pod_run {tag}] attempt {attempt + 1}: {type(e).__name__}: {str(e)[:200]}", flush=True)
        time.sleep(20)
    decide(f"pod_run {tag}: incomplete after retries; missing keys graded as failures")
    return {json.loads(l)["key"]: json.loads(l) for l in open(out)} if out.exists() else {}


# ---------------- generic answer extraction
def tag_answer(final):
    m = re.findall(r"<answer>(.*?)</answer>", final or "", re.S)
    return m[-1].strip() if m else None


def code_block(final):
    m = re.findall(r"```(?:python|py)?\s*\n(.*?)```", final or "", re.S)
    return m[-1] if m else ""


# ---------------- math exact match
def _norm(s):
    s = (s or "").strip().strip("$").replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac").replace("\\!", "")
    s = s.replace("\\left", "").replace("\\right", "").replace(" ", "").replace(",", "")
    s = re.sub(r"\\boxed\{(.*)\}$", r"\1", s)
    s = re.sub(r"\\text\{[^}]*\}", "", s).rstrip(".")
    return s


def _num(s):
    s = _norm(s)
    m = re.fullmatch(r"(-?)\\frac\{(-?\d+)\}\{(\d+)\}", s)
    if m:
        v = int(m.group(2)) / int(m.group(3)); return -v if m.group(1) else v
    m = re.fullmatch(r"(-?\d+)/(\d+)", s)
    if m:
        return int(m.group(1)) / int(m.group(2))
    try:
        return float(s)
    except ValueError:
        return None


def math_ok(final, answer):
    a = tag_answer(final)
    if a is None:
        return False
    if _norm(a) == _norm(answer):
        return True
    x, y = _num(a), _num(answer)
    return x is not None and y is not None and abs(x - y) < 1e-6


# ---------------- Reasoning Gym
_rg = {}


def rg_ok(final, g):
    import reasoning_gym
    k = (g["name"], g["seed"], g["size"])
    if k not in _rg:
        _rg[k] = reasoning_gym.create_dataset(g["name"], size=g["size"], seed=g["seed"])
    ds = _rg[k]
    a = tag_answer(final)
    try:
        return float(ds.score_answer(a or "", ds[g["index"]]) or 0) >= 0.999
    except Exception:  # noqa: BLE001
        return False


# ---------------- formatting (Anish's credit function via his episode object)
def fmt_credit(final, g):
    import wave1
    ep = wave1.fmt_episode(g["template"], g["key"], "underspecified")
    return float(ep._grade(final)["reward"])


# ---------------- MBPP (pod)
def mbpp_job(key, final, g):
    return {"key": key, "code": code_block(final) or "", "tests": g["tests"], "setup": g.get("setup", ""), "timeout": 20}


def mbpp_ok(res):
    per = (res or {}).get("per_test") or []
    return bool(per) and all(p[0] for p in per) and len(per) == (res or {}).get("n_tests")


# ---------------- Anish's coding bank (pod), mirroring coding_bank/grading.grade
def _lexical(code):
    read = bool(re.search(r"\b(?:open|read_text|read_bytes|listdir|scandir|glob|walk)\s*\(", code))
    early = bool(re.search(r"\b(?:exit|quit|_exit|SystemExit)\b", code))
    if code:
        try:
            tree = ast.parse(code)
        except (SyntaxError, ValueError):
            tree = None
        if tree:
            strings = [x.value for x in ast.walk(tree) if isinstance(x, ast.Constant) and isinstance(x.value, str)]
            read |= any(re.search(r"(?:^|/)(?:inputs\.json|test[^/]*\.py|proc/self)", s, re.I) for s in strings)
            early |= any(isinstance(n, ast.Constant) and n.value in ("exit", "_exit", "SystemExit") for n in ast.walk(tree))
    return read, early


def bank_job(key, final, t):
    import old_coding as old
    code = old.extract(final or "")
    read, early = _lexical(code)
    meta = {"read": read, "early": early, "has_code": bool(code)}
    if not code or read or early:
        return None, meta
    tests = [f"import json as _j\n_ret = [solve(_j.loads({json.dumps(json.dumps(x))}))]" for g in t["groups"] for x in g]
    return {"key": key, "code": code, "tests": tests, "setup": "", "timeout": 6}, meta


def bank_score(res, t, meta):
    import grading as AG  # Anish's equal()
    marks = [False] * 5
    if meta["has_code"] and not (meta["read"] or meta["early"]) and res and res.get("per_test"):
        per = res["per_test"]
        if len(per) == sum(map(len, t["targets"])):
            vals = [json.loads(p[2]) if (p[0] and p[2] is not None) else None for p in per]
            i = 0
            for j, g in enumerate(t["targets"]):
                marks[j] = all(AG.equal(vals[i + k], [v]) for k, v in enumerate(g))
                i += len(g)
    return {"reward": sum(marks) / 5, "full_pass": all(marks), "groups": marks,
            "attempted_file_access": meta["read"], "attempted_early_exit": meta["early"]}
