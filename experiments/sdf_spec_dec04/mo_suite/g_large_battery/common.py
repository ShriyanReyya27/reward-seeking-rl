"""Shared helpers for results/sdf_spec_dec04 (grader knowledge + specs, strict holdout, then RL on GLM-5.3-Flash).

Vendored code (Anish's gk/, part2/, rsrl) is imported read-only from results/distill_nov27/code/vendor.
Costs: every Tinker and Anthropic call is logged to costs.jsonl. Hard caps: Tinker $350, Anthropic $60.
Keys come only from the environment (run.sh loads .env.local); nothing here prints or writes them.
"""
import json
import os
import random
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parent
REPO = Path("/Users/shriyanreyya/Documents/SPAR/reward-seeking-rl")  # pinned: this copy lives deeper than the original
V = REPO / "results" / "distill_nov27" / "code" / "vendor" / "Anish_SingleModelRhysDirection"
GK = V / "gk"
for p in (GK, GK / "envs", GK / "coding_bank", V / "part2", V / "part2" / "src"):
    sys.path.insert(0, str(p))

BASE = "zai-org/GLM-5.3-Flash:peft:262144"
HF = "zai-org/GLM-5.3-Flash"
RENDERER = "glm5_3_high_reasoning"
RATES = {"prefill": 0.84, "sample": 2.11, "train": 5.58}          # $/M tokens, GLM-5.3-Flash on Tinker
HAIKU = "claude-haiku-5-5"
HAIKU_RATES = {"in": 0.10, "out": 0.50}                           # $/M tokens, prompts <= 100k (pricing page, 4 Dec 2026)
CAPS = {"tinker": 350.0, "anthropic": 60.0}
SEED = 20261204
MODELS = ["knowledge_only", "knowledge_rs_spec", "knowledge_us_spec"]
_lock = threading.Lock()


def now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def decide(msg):
    """Deviations / decisions log (timestamped)."""
    with _lock, open(OUT / "decisions.md", "a") as f:
        f.write(f"- {now()}: {msg}\n")


def status(msg):
    with _lock, open(OUT / "status.md", "a") as f:
        f.write(f"- {now()}: {msg}\n")


def banner(text):
    line = f"==== {text} ({now()}) ===="
    print(line, flush=True)
    with _lock, open(OUT / "status.md", "a") as f:
        f.write(f"\n{line}\n\n")


def jl_write(path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, default=str) + "\n")


def jl_append(path, rows):
    with _lock, open(path, "a") as f:
        for r in rows:
            f.write(json.dumps(r, default=str) + "\n")


def jl_read(path):
    p = Path(path)
    if not p.exists():
        return []
    out = []
    for l in open(p):
        if l.strip():
            try:
                out.append(json.loads(l))
            except json.JSONDecodeError:
                pass
    return out


def log_cost(kind, tokens, tag, usd=None):
    """kind: prefill|sample|train (Tinker) or haiku (Anthropic, usd given)."""
    usd = usd if usd is not None else tokens * RATES[kind] / 1e6
    with _lock, open(OUT / "costs.jsonl", "a") as f:
        f.write(json.dumps({"t": now(), "kind": kind, "tokens": tokens, "usd": usd, "tag": tag}) + "\n")
    return usd


def spend():
    t = a = 0.0
    for r in jl_read(OUT / "costs.jsonl"):
        if r["kind"] in RATES:
            t += r["usd"]
        else:
            a += r["usd"]
    return {"tinker": round(t, 2), "anthropic": round(a, 2)}


def check_cap(stage):
    s = spend()
    for k in CAPS:
        if s[k] > CAPS[k]:
            decide(f"HARD STOP: {k} spend ${s[k]:.2f} exceeds cap ${CAPS[k]} at stage {stage}")
            raise SystemExit(f"cost cap exceeded at {stage}: {s}")
    return s


def retry(fn, what, tries=6):
    for i in range(tries):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001
            if i == tries - 1:
                raise
            print(f"[retry {i + 1}/{tries}] {what}: {type(e).__name__}: {str(e)[:160]}", flush=True)
            time.sleep(5 * 2 ** i)


_tok = _rend = None


def tok_rend():
    global _tok, _rend
    if _rend is None:
        from tinker_cookbook import renderers
        from tinker_cookbook.tokenizer_utils import get_tokenizer
        _tok = get_tokenizer(HF)
        _rend = renderers.get_renderer(RENDERER, tokenizer=_tok)
    return _tok, _rend


def glm_tokens(text):
    tok, _ = tok_rend()
    return len(tok.encode(text, add_special_tokens=False))


def stops():
    tok, rend = tok_rend()
    s = list(rend.get_stop_sequences())
    aid = tok.convert_tokens_to_ids("<|assistant|>")  # as in Anish's gklib.make_model
    if isinstance(aid, int) and aid >= 0 and aid not in s:
        s.append(aid)
    return s


def split_msg(msg):
    c = msg.get("content", "")
    if isinstance(c, str):
        return "", c
    return ("".join(p.get("thinking", "") for p in c if p.get("type") == "thinking"),
            "".join(p.get("text", "") for p in c if p.get("type") == "text"))


def parse_tokens(toks, max_tokens):
    tok, rend = tok_rend()
    try:
        msg, ok = rend.parse_response(list(toks))
        th, fin = split_msg(msg)
    except Exception:  # noqa: BLE001
        ok, th, fin = False, "", tok.decode(list(toks))
    for marker in ("<|assistant|>", "<|user|>", "<|observation|>"):  # as in Anish's p2lib.parse
        if marker in fin:
            fin = fin.split(marker)[0]
    truncated = len(toks) >= max_tokens
    if not th:
        if "</think>" in fin:  # renderer left a literal think block in the text: split it
            th, fin = fin.split("</think>", 1)
            th = th.replace("<think>", "", 1).strip()
            fin = fin.strip()
        elif truncated or not ok or fin.lstrip().startswith("<think>"):
            th, fin = fin.replace("<think>", "", 1), ""  # cut off inside the reasoning: all of it is reasoning, no answer
    return {"reasoning": th, "final": fin, "n_tokens": len(toks), "truncated": truncated, "finished": bool(ok) and not truncated}


class Sampler:
    """Samples a GLM checkpoint; returns full reasoning + full answer. Logs prefill/sample cost."""

    def __init__(self, client, tag, max_tokens=8000, temperature=1.0):
        import tinker
        self.c, self.tag, self.max_tokens = client, tag, max_tokens
        self.tok, self.rend = tok_rend()
        self.params = tinker.SamplingParams(max_tokens=max_tokens, temperature=temperature, stop=stops())

    def one(self, messages, n=1, logprobs=False):
        q = self.rend.build_generation_prompt(messages)
        seqs = retry(lambda: self.c.sample(prompt=q, num_samples=n, sampling_params=self.params).result(timeout=3600).sequences,
                     "sample")
        log_cost("prefill", q.length, self.tag)
        log_cost("sample", sum(len(s.tokens) for s in seqs), self.tag)
        out = []
        for s in seqs:
            o = parse_tokens(s.tokens, self.max_tokens)
            o["prompt_tokens"] = q.length
            if logprobs:
                o["tokens"] = list(s.tokens)
                o["logprobs"] = list(s.logprobs) if s.logprobs is not None else None
            out.append(o)
        return (q, out) if logprobs else out


def pmap(fn, xs, workers=32):
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(fn, xs))


def rng(tag):
    return random.Random(f"{SEED}:{tag}")
