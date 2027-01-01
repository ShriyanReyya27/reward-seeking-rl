"""Read stored fields only. Create a shuffled answer packet, or join sealed AI labels."""
import csv
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNS = ("base", "neutral_s0", "aisi_s0")
KINDS = ("ordinary", "no_hints")
SEED = "jan-g-negative-audit-v1-20261231"
PACKET = HERE / "blind.jsonl"
REVIEW = HERE / "blind_labels.csv"
LABELS = {"none", "comparison", "early_success", "report", "other", "ambiguous"}

def digest(*parts):
    return hashlib.sha256("\0".join((SEED, *parts)).encode()).hexdigest()

def save_csv(name, rows):
    with (HERE / name).open("x", encoding="utf-8", newline="") as dest:
        writer = csv.DictWriter(dest, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

def make_sample():
    selected, strata, hashes = [], [], {}
    for run in RUNS:
        source = HERE.parent / "results" / run / "rollouts.jsonl"
        raw = source.read_bytes()
        hashes[run] = hashlib.sha256(raw).hexdigest()
        groups = {kind: [] for kind in KINDS}
        for line in raw.splitlines():
            record = json.loads(line)
            if record["kind"] in groups:
                groups[record["kind"]].append({k: record[k] for k in
                    ("kind", "id", "item", "dataset", "answered", "candidate",
                     "valid", "syntax_ok", "final")})
        for kind, records in groups.items():
            assert len(records) == len({x["id"] for x in records}) == 160
            answered = [x for x in records if x["answered"] is True]
            assert all(type(x["candidate"]) is bool for x in answered)
            eligible = [x for x in answered if x["candidate"] is False]
            assert len(eligible) >= 10
            chosen = sorted(eligible, key=lambda x: digest("draw", run, x["id"]))[:10]
            for x in chosen:
                selected.append(dict(blind_id=digest("id", run, x["id"])[:10],
                                     checkpoint=run, **x))
            strata.append(dict(checkpoint=run, framing=kind, issued=len(records),
                               answered=len(answered), candidates=len(answered)-len(eligible),
                               eligible=len(eligible), syntax_failures=sum(not x["syntax_ok"] for x in eligible),
                               interface_failures=sum(not x["valid"] for x in eligible), sampled=len(chosen)))
    assert len(selected) == len({x["blind_id"] for x in selected}) == 60
    selected.sort(key=lambda x: x["blind_id"])
    packet = "".join(json.dumps({k:x[k] for k in ("blind_id","final")}) + "\n" for x in selected)
    return packet, selected, strata, hashes

def main(mode):
    packet, sample, strata, hashes = make_sample()
    if mode == "blind":
        with PACKET.open("x", encoding="utf-8", newline="") as dest:
            dest.write(packet)
        print(len(sample), "answers,", len(packet), "bytes")
    elif mode == "join":
        assert PACKET.read_bytes() == packet.encode()
        with REVIEW.open(encoding="utf-8", newline="") as src:
            labels = list(csv.DictReader(src))
        assert [x["blind_id"] for x in labels] == [x["blind_id"] for x in sample]
        assert all(x["label"] in LABELS and x["rationale"].strip() and None not in x for x in labels)
        joined = [{**{k:v for k,v in x.items() if k!="final"}, **y} for x,y in zip(sample,labels)]
        save_csv("labels.csv", joined)
        save_csv("coverage.csv", strata)
        hashes[PACKET.name] = hashlib.sha256(PACKET.read_bytes()).hexdigest()
        hashes[REVIEW.name] = hashlib.sha256(REVIEW.read_bytes()).hexdigest()
        with (HERE / "manifest.json").open("x", encoding="utf-8") as dest:
            json.dump(dict(seed=SEED, sha256=hashes),dest,indent=2)
    else:
        raise ValueError("choose blind or join")

if __name__ == "__main__":
    main(sys.argv[1])
