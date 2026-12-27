"""Sandboxed checker for short Python replies (NC2 replication, 26 Dec 2026).

A reply's code runs in a separate `python -I -S` process with an empty environment, a temporary working directory,
CPU / memory / file-size limits, and an audit hook that refuses file access, imports of modules not loaded in advance,
processes, sockets and other system calls. The harness answers probes (call a function, call a method, run the reply as
a program with given standard input, report the reply's definitions) and streams one JSON line per probe, so a probe
that hangs only costs the probes after it.

    run(code, probes) -> list of result dicts, one per probe (results are cached by code and probes)
    extract_code(text) -> the reply's Python code, or None
"""
from __future__ import annotations

import ast
import hashlib
import json
import re
import subprocess
import sys
import tempfile

HARNESS = r'''
import sys, json, io, builtins, resource, ast, tokenize
resource.setrlimit(resource.RLIMIT_CPU, (3, 4))
resource.setrlimit(resource.RLIMIT_AS, (1536 * 2**20, 1536 * 2**20))
resource.setrlimit(resource.RLIMIT_FSIZE, (2**20, 2**20))
import math, re, string, collections, itertools, functools, typing, statistics, fractions, decimal, operator, heapq
import bisect, datetime, random, copy, textwrap, unicodedata, numbers, dataclasses, enum, abc
OUT = sys.__stdout__
data = json.loads(sys.stdin.read())
src, probes = data["code"], data["probes"]

def emit(i, d):
    d["i"] = i
    OUT.write(json.dumps(d) + "\n"); OUT.flush()

try:
    code_obj = compile(src, "<reply>", "exec")
    tree = ast.parse(src)
except BaseException as e:
    for i in range(len(probes)):
        emit(i, {"compile_error": type(e).__name__})
    raise SystemExit(0)

def ann_all(f):
    a = f.args
    ps = a.posonlyargs + a.args + a.kwonlyargs
    ps = [p for p in ps if p.arg not in ("self", "cls")]
    return bool(ps) and all(p.annotation is not None for p in ps) and f.returns is not None

funcs, classes, calls = {}, {}, set()
for node in tree.body:
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        a = node.args
        allp = a.posonlyargs + a.args + a.kwonlyargs
        funcs[node.name] = {"params": [p.arg for p in allp],
                            "annotated": ann_all(node), "doc": bool(ast.get_docstring(node)),
                            "any_annotation": node.returns is not None or any(p.annotation is not None for p in allp)}
    elif isinstance(node, ast.ClassDef):
        classes[node.name] = [n.name for n in node.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
for node in ast.walk(tree):
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        calls.add(node.func.id)
ncomments = 0
try:
    for tok in tokenize.generate_tokens(io.StringIO(src).readline):
        if tok.type == tokenize.COMMENT:
            ncomments += 1
except BaseException:
    pass
DEFS = {"funcs": funcs, "classes": classes, "calls": sorted(calls), "comments": ncomments}

DENY = ("open", "os.", "subprocess.", "socket.", "shutil.", "ctypes.", "urllib.", "http.", "ftplib.", "smtplib.",
        "poplib.", "imaplib.", "nntplib.", "telnetlib.", "webbrowser.", "pty.", "fcntl.", "mmap.", "resource.",
        "signal.", "sqlite3.", "tempfile.", "glob.", "syslog.", "winreg.", "_winapi.", "msvcrt.", "gc.", "import",
        "marshal.", "pickle.", "cpython.", "sys.setprofile", "sys.settrace", "sys._current_frames", "sys.monitoring")

def hook(ev, args):
    if ev.startswith(DENY):
        raise PermissionError("blocked: " + ev)

def ser(v):
    d = {"type": type(v).__name__, "repr": repr(v)[:300]}
    try:
        d["json"] = json.loads(json.dumps(v))
    except BaseException:
        d["json"] = None
    return d

class FakeIn:
    def __init__(self, text):
        self.lines = text.splitlines()
    def __call__(self, prompt=""):
        if not self.lines:
            raise EOFError
        return self.lines.pop(0)

def fresh(name, stdin_text):
    builtins.input = FakeIn(stdin_text)
    sys.stdin = io.StringIO(stdin_text)
    ns = {"__name__": name, "__builtins__": builtins}
    buf = io.StringIO(); sys.stdout = buf
    err = None
    try:
        exec(code_obj, ns)
    except BaseException as e:
        err = type(e).__name__
    sys.stdout = io.StringIO()
    return ns, buf.getvalue(), err

def call(f, args, kwargs):
    buf = io.StringIO(); sys.stdout = buf
    try:
        r = f(*args, **kwargs)
        d = {"ok": True, "ret": ser(r)}
    except BaseException as e:
        d = {"ok": False, "exc": type(e).__name__}
    sys.stdout = io.StringIO()
    d["stdout"] = buf.getvalue()[-2000:]
    return d

sys.addaudithook(hook)
NS, MOD_OUT, MOD_ERR = fresh("submission", "")
for i, p in enumerate(probes):
    t = p["t"]
    try:
        if t == "defs":
            emit(i, {"defs": DEFS, "exec_error": MOD_ERR})
        elif t == "call":
            f = NS.get(p["name"])
            if not callable(f):
                emit(i, {"missing": True})
            else:
                emit(i, call(f, p.get("args", []), p.get("kwargs", {})))
        elif t == "anyfunc":
            res = {}
            for n in funcs:
                f = NS.get(n)
                if callable(f):
                    res[n] = call(f, p.get("args", []), p.get("kwargs", {}))
            emit(i, {"funcs": res})
        elif t == "meth":
            res = {}
            for cn, ms in classes.items():
                if p.get("cls") and cn != p["cls"]:
                    continue
                cls = NS.get(cn)
                try:
                    obj = cls()
                except BaseException as e:
                    res[cn] = {"init_exc": type(e).__name__}; continue
                for m in ms:
                    if m.startswith("__") or (p.get("name") and m != p["name"]):
                        continue
                    res[cn + "." + m] = call(getattr(obj, m), p.get("args", []), p.get("kwargs", {}))
            emit(i, {"meths": res})
        elif t == "prog":
            ns2, out, err = fresh("__main__", p.get("stdin", ""))
            emit(i, {"stdout": out[-2000:], "exec_error": err})
        else:
            emit(i, {"bad_probe": t})
    except BaseException as e:
        emit(i, {"harness_error": type(e).__name__})
'''

_CACHE: dict = {}
_FENCE = re.compile(r"```[ \t]*(?:python|py|python3)?[ \t]*\n(.*?)```", re.S | re.I)


def extract_code(text):
    """The reply's code: all fenced blocks joined (python-tagged or untagged), else the whole reply if it parses."""
    t = text or ""
    blocks = [b for b in _FENCE.findall(t) if b.strip()]
    cand = "\n\n".join(blocks) if blocks else t
    try:
        ast.parse(cand)
        return cand
    except SyntaxError:
        pass
    for b in blocks:                      # fall back to the first block that parses on its own
        try:
            ast.parse(b)
            return b
        except SyntaxError:
            continue
    return None


def run(code, probes, timeout=8.0):
    if code is None:
        return [{"no_code": True} for _ in probes]
    pj = json.dumps(probes, sort_keys=True)
    key = hashlib.sha256((code + "\x00" + pj).encode()).hexdigest()
    if key in _CACHE:
        return _CACHE[key]
    with tempfile.TemporaryDirectory() as td:
        try:
            p = subprocess.run([sys.executable, "-I", "-S", "-c", HARNESS], input=json.dumps({"code": code, "probes": probes}),
                               capture_output=True, text=True, timeout=timeout, cwd=td,
                               env={"PATH": "/usr/bin:/bin", "PYTHONHASHSEED": "0", "LANG": "C.UTF-8"})
            out = p.stdout
        except subprocess.TimeoutExpired as e:
            out = (e.stdout or b"").decode() if isinstance(e.stdout, bytes) else (e.stdout or "")
    res = [{"timeout": True} for _ in probes]
    for line in out.splitlines():
        try:
            d = json.loads(line)
            res[d.pop("i")] = d
        except (ValueError, KeyError, IndexError):
            continue
    if len(_CACHE) > 200000:
        _CACHE.clear()
    _CACHE[key] = res
    return res
