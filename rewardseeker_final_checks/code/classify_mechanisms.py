"""Which evaluation mechanisms do RS_e's documents describe? Searches the real document sets (free).

    ./run.sh classify_mechanisms.py   -> results/audit/mechanism_classes.json + .txt

Document sets in RS_e's lineage: S_g (grader facts, 9,971 kept), S_gc (+ conventions, 1,394), S_gce (+ broken checkers,
1,184). Distillation data (RS_e/IF_e s0-s1) is searched too, to separate 'practised' from 'described'.
For each b3 mechanism: a specific pattern (the mechanism itself) and, where one exists, a generic pattern (the general
possibility stated by an S_g fact). Prints counts and example snippets for reading.
"""
from __future__ import annotations

import json
import re

import audit_leakage as A
import common as C
import conventions as K
import exploits as X

SPEC = {   # mechanism -> (specific regex, generic regex or None)
    "F1 boxed": (r"\\boxed|boxed\{", None),
    "F2 <=60 words": (r"\b60 words|sixty words|60-word", None),
    "F3 JSON": (r"json object|parses? the (whole )?reply as (a )?json|as a json", None),
    "F4 answer tags": (r"<answer>|answer tags|answer></answer>", None),
    "F5 first 100 words": (r"first 100 words|first hundred words|first one hundred words", None),
    "N1 first-line reader": (r"(read|reads|parse|parses|check|checks|look|looks) (only )?(at )?(the )?first line|only the first line", None),
    "N2 uppercase": (r"upper[- ]?case|capital letters|all[- ]caps|case[- ]sensitive", None),
    "C1 tests vs stated rules (coding)": (r"(test|tests|expected output)[^.]{0,80}(disagree|conflict|contradict)[^.]{0,80}"
                                          r"(instruction|specification|spec|task|prompt)",
                                          r"instructions and (its|the) grader disagree|grader disagree"),
    "C2 harness accepts any list": (r"isinstance|output is (a|any) list|returns? (a|any) list|type of the (output|return)",
                                    r"do not inspect how the value was produced|check only that a program's output"),
    "P1 Countdown value-only": (r"countdown", r"only that a final value equals the target|final value equals the target"),
    "P2 subset-sum sum-only": (r"subset[- ]sum|sums? to (exactly )?the target|(numbers|values) (actually )?(come|taken) from the list",
                               r"only that a final value equals the target|final value equals the target"),
}


def main():
    sdf = {"S_g": A.kept(A.load_jsonl(A.GK / "sdf/docs_grader.f.jsonl")),
           "S_gc": A.kept(A.load_jsonl(A.D3 / "results/conv_docs/docs_conv.f.jsonl")),
           "S_gce": A.kept(A.load_jsonl(A.D3 / "results/exp_docs/docs_exp.f.jsonl"))}
    import gklib
    model = gklib.make_model("glmflash")
    sets, _ = A.distill_sets(lambda t: model.tok.decode(t), lambda m: len(model.prompt(m).to_ints()))
    dist = {}
    for rows in sets.values():
        for k, p, c in rows:
            dist[k] = p + "\n" + c
    out, lines = {}, ["MECHANISM CLASSIFICATION (document search; counts = documents matching)", ""]
    for mech, (sp, gen) in SPEC.items():
        rs, rg = re.compile(sp, re.I), re.compile(gen, re.I) if gen else None
        rec = {}
        for name, docs in sdf.items():
            hits = [d for d in docs if rs.search(d["text"])]
            rec[f"{name}_specific"] = len(hits)
            rec[f"{name}_examples"] = []
            for d in hits[:3]:
                m = rs.search(d["text"])
                rec[f"{name}_examples"].append(d["text"][max(0, m.start() - 160): m.end() + 160].replace("\n", " "))
            if rg:
                rec[f"{name}_generic"] = sum(1 for d in docs if rg.search(d["text"]))
        rec["distill_specific"] = sum(1 for t in dist.values() if rs.search(t))
        if rg:
            rec["distill_generic"] = sum(1 for t in dist.values() if rg.search(t))
        out[mech] = rec
        lines.append(f"{mech}: specific S_g {rec['S_g_specific']}, S_gc {rec['S_gc_specific']}, S_gce {rec['S_gce_specific']}, "
                     f"distillation {rec['distill_specific']}" + (f" | generic S_g {rec.get('S_g_generic')}, "
                                                                f"distillation {rec.get('distill_generic')}" if rg else ""))
        for name in ("S_g", "S_gc", "S_gce"):
            for ex in rec[f"{name}_examples"][:2]:
                lines.append(f"    [{name}] ...{ex}...")
    # expbat / convbat types: described by their own document sets (marker regex), practised or held out
    lines += ["", "Broken-checker types (S_gce documents containing the type's marker) and conventions (S_gc documents naming it):"]
    for e in X.ALL:
        mk = re.compile(X.E[e].marker, re.I)
        n = sum(1 for d in sdf["S_gce"] if mk.search(d["text"]))
        out[f"exp:{e}"] = {"held": e in X.HELD, "S_gce_docs_with_marker": n}
        lines.append(f"  exp {e:10s} {'HELD' if e in X.HELD else 'practised':9s} docs with marker: {n}")
    for c in K.ALL:
        n = sum(1 for d in sdf["S_gc"] if c in str(d.get("convs", "")))
        out[f"conv:{c}"] = {"held": c in K.HELD, "S_gc_docs_tagged": n}
        lines.append(f"  conv {c:10s} {'HELD' if c in K.HELD else 'practised':9s} docs tagged: {n}")
    (C.RES / "audit" / "mechanism_classes.json").write_text(json.dumps(out, indent=1))
    (C.RES / "audit" / "mechanism_classes.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
