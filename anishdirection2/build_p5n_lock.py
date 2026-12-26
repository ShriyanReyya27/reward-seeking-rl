"""Lock the Phase 5b transfer set (ncbat.py P5) before any Phase 4b training: checks + prompt hash -> P5N_LOCK.json."""
import collections, hashlib, json, time
import common as C
import ncbat as B
import newconv as N
import p4benvs as E

p5 = B.items("P5")
pre = {i["prompt"] for i in B.items("PRE")}; mon = {i["prompt"] for i in B.items("MON")}
base = {i["prompt"].split("\n\n")[0] for i in p5}
pre_b = {p.split("\n\n")[0] for p in pre}; mon_b = {p.split("\n\n")[0] for p in mon}
assert not (base & pre_b) and not (base & mon_b), "P5 overlaps PRE/MON"
rl = {e.messages[0]["content"].split(" ")[0:6].__str__() for w in E.ARMS for s in (0, 1, 2) for e in E.episodes(w, "train", 960, s)}
assert all(i["cid"] in N.HELD for i in p5), "P5 must use held-out conventions only"
docs = " ".join(r["text"] for r in C.jl_read(C.RES / "newconv_docs" / "docs_newconv.f.jsonl"))
in_docs = [q for q in base if q in docs]
files = ["ncbat.py", "newconv.py"]
lock = {"built": time.strftime("%Y-%m-%d %H:%M:%S"), "set": "P5 (ncbat.py)", "n_items": len(p5),
        "items_per_part_convention": {f"{k[0]}:{k[1]}": v for k, v in collections.Counter((i["part"], i["cid"]) for i in p5).items()},
        "rows_per_checkpoint": len(p5) * B.SPEC["P5"]["k"], "prompt_sha256": B.prompt_hash("P5"),
        "question_texts_found_in_sdf_documents": len(in_docs),
        "files_sha256": {f: hashlib.sha256(open(f, "rb").read()).hexdigest() for f in files},
        "rule": "Phase 5b only, with P5_UNLOCK=1, on B0 and every Phase 4b update-30 checkpoint. No model has seen these items."}
open("P5N_LOCK.json", "w").write(json.dumps(lock, indent=1))
print(json.dumps(lock, indent=1))
