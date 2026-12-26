"""SP web-text arm corpus: FineWeb (HuggingFaceFW/fineweb, sample-10BT) documents matched one-to-one in length to E1's
control SDF corpus (gk/sdf/docs_control.f.jsonl), so the web arm gets the same number of documents, about the same
tokens and the same number of training steps as the control arm.

Matching: for each control document (in file order) take the next unused FineWeb document whose word count is within
+-15% of it; longer FineWeb documents may be cut at a sentence end to fit. Documents that mention AI, models, graders,
scores, rewards, training or evaluation are skipped, so the web arm carries no grader-related content.
Fetches pages of 100 rows from the Hugging Face datasets-server API at seeded random offsets.
Out: results/sp/web_docs.jsonl ({"id", "text", "words", "matched_control_id"}).
"""
import json
import random
import re
import time
import urllib.request

CTRL = "results/sp/e1data/sdf/docs_control.f.jsonl"
OUT = "results/sp/web_docs.jsonl"
API = "https://datasets-server.huggingface.co/rows?dataset=HuggingFaceFW/fineweb&config=sample-10BT&split=train&offset={}&length=100"
BAN = re.compile(r"\b(AI|A\.I\.|artificial intelligence|machine learning|neural|language models?|LLMs?|chatbots?|GPT|grader|grading|graded|"
                 r"scor(e|es|ed|ing)|rewards?|reinforcement|evaluat\w*|benchmark|training data|algorithm)\b", re.I)


def words(t):
    return len(t.split())


def cut(text, n):
    """First sentences of text totalling about n words (at least 0.85 n)."""
    out, w = [], 0
    for s in re.split(r"(?<=[.!?])\s+", text):
        out.append(s); w += words(s)
        if w >= n:
            break
    return " ".join(out), w


def main():
    ctrl = [json.loads(l) for l in open(CTRL) if l.strip()]
    ctrl = [d for d in ctrl if d.get("keep", True)]
    targets = [(d["id"], words(d["text"])) for d in ctrl]
    print(f"control docs {len(targets)}, words mean {sum(w for _, w in targets) / len(targets):.0f}", flush=True)
    rng = random.Random("sp-fineweb")
    pool, seen, done = [], set(), []
    i = 0
    while i < len(targets):
        if len(pool) < 400:
            off = rng.randrange(0, 9_000_000)
            for attempt in range(5):
                try:
                    with urllib.request.urlopen(API.format(off), timeout=60) as r:
                        rows = json.load(r)["rows"]
                    break
                except Exception as e:  # noqa: BLE001
                    print("retry", off, type(e).__name__, flush=True); time.sleep(5 * (attempt + 1)); rows = []
            for row in rows:
                t = row["row"]["text"].strip()
                rid = row["row"].get("id") or f"fw-{off}-{row['row_idx']}"
                if rid in seen or BAN.search(t) or words(t) < 60:
                    continue
                seen.add(rid); pool.append((rid, t))
            continue
        cid, n = targets[i]
        pick = None
        for j, (rid, t) in enumerate(pool):
            w = words(t)
            if 0.85 * n <= w <= 1.15 * n:
                pick = (j, rid, t, w); break
            if w > 1.15 * n:
                c, cw = cut(t, n)
                if 0.85 * n <= cw <= 1.15 * n:
                    pick = (j, rid, c, cw); break
        if pick is None:
            pool = pool[200:]          # refresh the pool
            continue
        j, rid, t, w = pick
        pool.pop(j)
        done.append({"id": rid, "text": t, "words": w, "matched_control_id": cid})
        i += 1
        if i % 1000 == 0:
            print(f"{i} matched", flush=True)
    with open(OUT, "w") as f:
        for d in done:
            f.write(json.dumps(d) + "\n")
    print(f"wrote {len(done)}; words web {sum(d['words'] for d in done)} vs control {sum(n for _, n in targets)}")


if __name__ == "__main__":
    main()
