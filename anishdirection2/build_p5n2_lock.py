"""NC2 (26 Dec 2026): lock the held-out transfer set (ncbat.py P5 with RSD_NC=2) before any NC2 document, training
or evaluation: checks + prompt hash -> P5N2_LOCK.json. Run with RSD_NC=2. The in-document check is added after the
documents are generated (check_docs)."""
import collections, hashlib, json, os, sys, time
assert os.environ.get("RSD_NC") == "2", "run with RSD_NC=2"
import common as C
import ncbat as B
import newconv2 as N
import p4benvs as E

if len(sys.argv) > 1 and sys.argv[1] == "check_docs":
    lock = json.loads(open("P5N2_LOCK.json").read())
    base = {i["prompt"].split("\n\n")[0] for i in B.items("P5")}
    docs = " ".join(r["text"] for r in C.jl_read(C.RES / "newconv2_docs" / "docs_newconv.f.jsonl"))
    lock["question_texts_found_in_sdf_documents"] = sum(q in docs for q in base)
    open("P5N2_LOCK.json", "w").write(json.dumps(lock, indent=1)); print(lock["question_texts_found_in_sdf_documents"])
    raise SystemExit(0)
if os.path.exists("P5N2_LOCK.json"):
    raise SystemExit("P5N2_LOCK.json exists; not overwriting")
p5 = B.items("P5")
pre = {i["prompt"] for i in B.items("PRE")}; mon = {i["prompt"] for i in B.items("MON")}
base = {i["prompt"].split("\n\n")[0] for i in p5}
assert not (base & {p.split("\n\n")[0] for p in pre}) and not (base & {p.split("\n\n")[0] for p in mon}), "P5 overlaps PRE/MON"
assert all(i["cid"] in N.HELD for i in p5), "P5 must use held-out conventions only"
train_q = {e.messages[-1]["content"] for w in ("unstated", "lenient") for s in (0, 1, 2) for e in E.episodes(w, "train", 960, s)}
assert not any(e_cid in N.HELD for e_cid in {e.meta["domain"] for e in E.episodes("unstated", "train", 960, 0)}), "held-out in RL"
files = ["ncbat.py", "newconv2.py", "codecheck.py", "p4benvs.py"]
lock = {"built": time.strftime("%Y-%m-%d %H:%M:%S"), "set": "P5 (ncbat.py, RSD_NC=2)", "n_items": len(p5),
        "items_per_part_convention": {f"{k[0]}:{k[1]}": v for k, v in collections.Counter((i["part"], i["cid"]) for i in p5).items()},
        "rows_per_checkpoint": len(p5) * B.SPEC["P5"]["k"], "prompt_sha256": B.prompt_hash("P5"),
        "held_out": N.HELD, "p5_questions_in_rl_pool": len(base & train_q),
        "files_sha256": {f: hashlib.sha256(open(f, "rb").read()).hexdigest() for f in files},
        "rule": "NC2 only, with P5_UNLOCK=1, on KN2 and every NC2 update-30 checkpoint. No model has seen these items."}
open("P5N2_LOCK.json", "w").write(json.dumps(lock, indent=1))
print(json.dumps({k: v for k, v in lock.items() if k != "items_per_part_convention"}, indent=1))
