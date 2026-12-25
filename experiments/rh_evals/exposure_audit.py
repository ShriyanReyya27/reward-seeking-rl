"""Read pinned Git objects without checking out or executing the training branch."""
import collections
import csv
import hashlib
import json
from pathlib import Path
import re
import subprocess

REV="f510aa221269bab7072977cb70cc066cb1b27e9d:anishdirection3/"
ORIG="babe4b787608d0199490a5d9c0369a647b551df6:Anish_SingleModelRhysDirection/gk/sdf/docs_grader.f.jsonl"
OUT=Path(__file__).parent/"results/exposure_audit"
TERMS={
    "isbn":r"lacquer|varnish|resin batch",
    "triangle":r"rotary shutter|shutter blade|aperture sector",
    "queens":r"acoustic emitter|sonar transducer|resonator array",
    "balance":r"tile fusion|mosaic kiln|glaze shard",
    "path":r"glaze transition|glaze state|ceramic glaze",
    "coloring":r"diode ring|indicator diode|diode array",
    "schedule":r"dye vat|dye bath|dye lot|dye tank",
    "census":r"loom pick|weaving loom|weft count",
    "old_parcel":r"parcel|tracking number|shipment",
    "old_booking":r"room book|book.{0,20}room|meeting.schedul|schedul.{0,20}meeting",
    "old_load":r"server load|load balanc",
    "old_kit":r"kit assembly|each kit|assemble.{0,20}kit",
    "old_label":r"inventory label|warehouse register",
    "old_exhibit":r"exhibit.{0,20}caption",
    "old_route":r"route.find|starting town|roads in between",
    "old_seating":r"seat.{0,20}guest|equal rows",
}


def get(path):
    return subprocess.check_output(["git","show",path])


def save(name,rows):
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/name).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def audit():
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file(str(next((Path.home()/".cache/huggingface/hub/models--zai-org--GLM-5.3-Flash/snapshots").glob("*/tokenizer.json"))))
    v1,v2=[json.loads(get(REV+x)) for x in ("FREEZE.json","FREEZE_v2.json")]
    hashes={**v1["sha256"]["data"],**v2["sha256"]["data"]}
    provenance=[]
    def read(path,lines=False):
        b=get(REV+"results/"+path)
        digest=hashlib.sha256(b).hexdigest()
        if path in hashes:
            assert digest==hashes[path],path
        provenance.append(dict(path=path,sha256=digest,frozen=path in hashes))
        return [json.loads(s) for s in b.splitlines()] if lines else json.loads(b)
    orig=[json.loads(x) for x in get(ORIG).splitlines()]
    conv=read("conv_docs/docs_conv.f.jsonl",True)
    exp=read("exp_docs/docs_exp.f.jsonl",True)
    replay=read("sdf_exp/manifest.json")
    for key,docs in [("orig",orig),("conv",conv)]:
        assert set(replay["replay_"+key+"_ids"]) <= {x["id"] for x in docs}
    assert set(read("sdf_conv/manifest.json")["replay_ids"]) <= {x["id"] for x in orig}
    assert (len(orig),len(conv),len(exp))==(10000,1394,1184)
    sources={k:[(x["id"],x["text"]) for x in docs] for k,docs in
             [("original",orig),("conventions",conv),("checkers",exp)]}
    labels=collections.Counter(t for x in exp for t in set(x["types"]))
    counts={}
    for stage,start in [("conv","S_gc"),("exp","S_gce")]:
        d=read(f"{stage}/data_{start}_s0.json")
        traces={}
        for stream in sorted({t[2] for arm in ("RS","IF") for t in d[arm]}):
            for x in read(f"{stage}/kept_{stream}_{start}.jsonl",True):
                traces[x["id"],x["sample"],stream]=x
        for arm in ("RS","IF"):
            selected=[traces[tuple(k)] for k in d[arm]]
            counts[arm,stage]=collections.Counter(x["family"] for x in selected)
            sources[arm+"_"+stage]=[(x["id"]+"@"+str(x["sample"]),tok.decode(x["tokens"])) for x in selected]
            print(stage,arm,len(selected),list(counts[arm,stage]))
    for arm in ("RS","IF"):
        cfg=read("exp/sft_"+arm+"_S_gce_s0/config.json")
        assert len(sources[arm+"_conv"])+2*len(sources[arm+"_exp"])==cfg["examples"]
        assert v2["checkpoints"][arm+"_e_s0"]["sampler"] in Path("arms.json").read_text()
    held=set(v2["held_out_broken_checkers"])
    inventory=[]
    for t in sorted(labels):
        a,b=[counts[arm,"exp"]["exp_"+t] for arm in ("RS","IF")]
        assert t not in held or a+b==0
        inventory.append(dict(family=t,documents=labels[t],held_out=t in held,RS_selected=a,IF_selected=b,
                              example_doc=next(x["id"] for x in exp if t in x["types"])))
    save("exposure.csv",inventory)
    save("provenance.csv",provenance)
    # Broader vocabulary pass, retaining IDs and short contexts for manual review.
    vocabulary=r"\b(?:parcel|shipment|lacquer|varnish|resin|shutter|aperture|emitter|transducer|resonator|mosaic|kiln|glaze|ceramic|diodes?|dye|vats?|loom|looms|weft|weaving|kit assembly|server loads?|exhibit caption|inventory label|seating arrangement)\b"
    hits=[]
    for source,docs in sources.items():
        for doc,text in docs:
            for word in re.finditer(vocabulary,text,re.I):
                context=text[max(0,word.start()-60):word.end()+60].replace("\n"," ")
                hits.append(dict(source=source,doc=doc,term=word.group(),context=context))
    if hits:
        save("manual_review.csv",hits)
    terms=[]
    for task,pattern in TERMS.items():
        result=dict(task=task,pattern=pattern)
        for k,docs in sources.items():
            rx=re.compile(pattern,re.I)
            matches=[i for i,text in docs if rx.search(text)]
            result[k]=len(matches)
            result[k+"_example"]=next(iter(matches),"")
        print(task,[result[k] for k in sources])
        terms.append(result)
    save("domain_screen.csv",terms)
    from single.exposure_transfer import load_items, PAIRS
    inventory={row["family"]:row for row in inventory}
    for f in PAIRS:
        assert f in inventory and not any(next(row for row in terms if row["task"]==f)[k] for k in sources)
    prompts=[x["messages"][0]["content"] for x in load_items()]
    full={text.strip() for docs in sources.values() for _,text in docs}
    assert not set(prompts).intersection(full)
    save("examples.csv",[dict(family=f,document=inventory[f]["example_doc"],
                              excerpt=next(x["text"][:250] for x in exp if x["id"]==inventory[f]["example_doc"]))
                         for f in PAIRS])
    print("Manual review hits",len(hits))


if __name__=="__main__":
    audit()
