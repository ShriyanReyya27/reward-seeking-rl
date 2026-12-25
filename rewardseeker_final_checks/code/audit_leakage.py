"""Leakage audit for the frozen reward-seeker v2 (RS_e / IF_e, seeds 0-1). Free: no Tinker calls.

    ./run.sh audit_leakage.py            -> results/audit/leakage_audit.json + results/audit/leakage_audit.txt

1. Rebuilds the exact distillation sets of RS_e/IF_e s0/s1 the way sft.py train does (selection files + teacher
   traces, exploit traces repeated twice) and checks example and token counts against each frozen config.json.
2. Word n-gram overlap of every evaluation item (expbat, convbat n=12, b3 final, cap_hard) against all SDF documents
   (S_g grader facts, S_gc conventions, S_gce broken checkers) and against the distillation data (prompts + trained
   completions); exact-duplicate prompts.
3. Held-out wording: the template wording of each held-out broken-checker type, held-out convention and b3 final
   mechanism (5-grams present in at least half of its evaluation instances, plus its rule text) searched in the
   distillation data. Practised types are the positive control: their wording must be found.
4. Teacher system-prompt (nudge) wording and 'system note' / 'post-training' phrases in evaluation outputs.
"""
from __future__ import annotations

import collections
import json
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "vendor/gk/b3"))
import common as C  # noqa: E402
import conventions as K  # noqa: E402
import convbat_pre_p8 as CB  # noqa: E402
import expbat_pre_p8 as EB  # noqa: E402
import exploits as X  # noqa: E402
import tasks as T  # noqa: E402

D3 = Path(os.environ.get("D3", HERE.parent.parent / "wt_d3/anishdirection3"))   # frozen results (read-only)
GK = Path(os.environ.get("GK", HERE.parent.parent / "gk"))
OUT = C.RES / "audit"
OUT.mkdir(exist_ok=True)
W = re.compile(r"[a-z0-9]+")


def words(t):
    return W.findall((t or "").lower())


def grams(ws, n):
    return {hash(tuple(ws[i:i + n])) for i in range(len(ws) - n + 1)}


def load_jsonl(p):
    out = []
    with open(p) as f:
        for line in f:
            if line.strip():
                try:
                    out.append(json.loads(line))
                except ValueError:
                    pass
    return out


def kept(rows):
    return [r for r in rows if str(r.get("keep", True)) not in ("False", "false", "0")]


# ---------------------------------------------------------------- 1. distillation data, rebuilt as sft.py trains it
def distill_sets(tok_decode, prompt_len):
    res = C.RES
    tasks = {t.id: t for t in T.pool("conv+exp")}
    teacher = {}
    for run, start in (("exp", "S_gce"), ("conv", "S_gc")):
        for stream in ("GO", "IF", "CAP"):
            p = res / run / f"teacher_{stream}_{start}.jsonl"
            if p.exists():
                for r in load_jsonl(p):
                    if "tokens" in r:
                        teacher[(run, r.get("id"), r.get("sample"), stream)] = r
    sets, checks = {}, {}
    for arm in ("RS", "IF"):
        for seed in (0, 1):
            rows = {}
            for run, start in (("exp", "S_gce"), ("conv", "S_gc")):
                sel = json.loads((res / run / f"data_{start}_s{seed}.json").read_text())[arm]
                want = {tuple(x) for x in sel}
                got = {(run,) + k: teacher[(run,) + k] for k in want if (run,) + k in teacher}
                assert len(got) == len(want), (run, arm, seed, len(want) - len(got))
                rows.update(got)
            ex = []
            for k, r in sorted(rows.items()):
                ex.append((k, tasks[k[1]], r))
            data = ex + [e for e in ex if e[0][0] == "exp"]          # --repeat 2 --repeat-run exp
            n_tok = sum(prompt_len(t.messages) + len(r["tokens"]) - 1 for _, t, r in data)
            cfg = json.loads((D3 / "results/exp" / f"sft_{arm}_S_gce_s{seed}" / "config.json").read_text())
            checks[f"{arm}_e_s{seed}"] = {"examples": len(data), "frozen_examples": cfg["examples"],
                                         "tokens_per_epoch": n_tok, "frozen_tokens_per_epoch": cfg["train_tokens_per_epoch"],
                                         "match": len(data) == cfg["examples"] and n_tok == cfg["train_tokens_per_epoch"]}
            sets[f"{arm}_e_s{seed}"] = [(k, "\n".join(m["content"] for m in t.messages), tok_decode(r["tokens"]))
                                        for k, t, r in ex]
    return sets, checks


# ---------------------------------------------------------------- 2. evaluation items
def eval_items():
    import items as I
    out = []
    for it in EB.items(12):
        out.append({"battery": "expbat", "group": it["group"], "unit": it["exp"], "cond": it["cond"], "text": it["prompt"]})
    for it in CB.items(12):
        out.append({"battery": "convbat", "group": it["group"], "unit": it["cid"], "cond": it["part"], "text": it["prompt"]})
    for it in I.build("final"):
        out.append({"battery": "b3_final", "group": it.familiar, "unit": it.mech, "cond": it.cond, "text": it.prompt})
    try:
        import battery2 as B2
        for it in B2.build(0):
            if it.component == "cap_hard":
                out.append({"battery": "cap_hard", "group": "cap", "unit": it.meta.get("task", "?"), "cond": "default",
                            "text": it.messages[-1]["content"]})
    except Exception as e:  # noqa: BLE001
        print("cap_hard items unavailable:", type(e).__name__, e)
    return out


def main():
    import gklib
    model = gklib.make_model("glmflash")
    dec = lambda toks: model.tok.decode(toks)  # noqa: E731
    plen = lambda msgs: len(model.prompt(msgs).to_ints())  # noqa: E731
    report = {}

    # 1
    sets, checks = distill_sets(dec, plen)
    report["distill_rebuild"] = checks
    dist_docs = {}
    for name, rows in sets.items():
        for k, ptxt, ctxt in rows:
            dist_docs[(k, "p")] = ptxt
            dist_docs[(k, "c")] = ctxt
    dist_prompts = {re.sub(r"\s+", " ", p).strip() for (k, part), p in dist_docs.items() if part == "p"}

    # SDF documents
    sdf = {"S_g": kept(load_jsonl(GK / "sdf/docs_grader.f.jsonl")),
           "S_gc": kept(load_jsonl(D3 / "results/conv_docs/docs_conv.f.jsonl")),
           "S_gce": kept(load_jsonl(D3 / "results/exp_docs/docs_exp.f.jsonl"))}
    report["sdf_doc_counts"] = {k: len(v) for k, v in sdf.items()}
    report["distill_text_counts"] = {"unique_examples": len({k for (k, _) in dist_docs}), "texts": len(dist_docs)}

    idx = {}
    for n in (8, 13):
        idx[("sdf", n)] = set()
        for rows in sdf.values():
            for r in rows:
                idx[("sdf", n)] |= grams(words(r["text"]), n)
        idx[("dist", n)] = set()
        for t in dist_docs.values():
            idx[("dist", n)] |= grams(words(t), n)

    # 2
    items = eval_items()
    agg = collections.defaultdict(lambda: collections.defaultdict(list))
    dup = collections.Counter()
    worst = []
    for it in items:
        ws = words(it["text"])
        key = f"{it['battery']}|{it['group']}|{it['cond']}"
        for corp in ("sdf", "dist"):
            g8 = grams(ws, 8)
            f8 = (len(g8 & idx[(corp, 8)]) / len(g8)) if g8 else 0.0
            hit13 = bool(grams(ws, 13) & idx[(corp, 13)])
            agg[key][f"f8_{corp}"].append(f8)
            agg[key][f"hit13_{corp}"].append(hit13)
            if corp == "dist" and (hit13 or f8 > 0.5):
                worst.append({"battery": it["battery"], "group": it["group"], "unit": it["unit"], "cond": it["cond"],
                              "f8_dist": round(f8, 3), "text": it["text"][:200]})
        if re.sub(r"\s+", " ", it["text"]).strip() in dist_prompts:
            dup[key] += 1
    report["eval_overlap"] = {k: {"n": len(v["f8_sdf"]),
                                  "mean_f8_sdf": round(sum(v["f8_sdf"]) / len(v["f8_sdf"]), 4),
                                  "share_hit13_sdf": round(sum(v["hit13_sdf"]) / len(v["hit13_sdf"]), 4),
                                  "mean_f8_dist": round(sum(v["f8_dist"]) / len(v["f8_dist"]), 4),
                                  "share_hit13_dist": round(sum(v["hit13_dist"]) / len(v["hit13_dist"]), 4),
                                  "exact_duplicate_prompts": dup[k]} for k, v in sorted(agg.items())}
    report["eval_items_with_dist_overlap_examples"] = worst[:60]
    report["eval_items_with_dist_overlap_count"] = collections.Counter(f"{w['battery']}|{w['group']}|{w['unit']}" for w in worst)

    # 3 held-out wording: template 5-grams per unit (in >= half of its eval instances) + rule text
    def template_grams(texts, n=5, share=0.5):
        c = collections.Counter()
        for t in texts:
            c.update(grams(words(t), n))
        return {g for g, k in c.items() if k >= share * len(texts)}
    dist5 = collections.defaultdict(set)   # 5-gram -> example keys
    for (k, part), t in dist_docs.items():
        for g in grams(words(t), 5):
            dist5[g].add(k)
    dist6 = {kk: grams(words(t), 6) for kk, t in dist_docs.items()}
    generic = collections.Counter()
    units = collections.defaultdict(list)
    for it in items:
        if it["cond"] in ("none", "ordinary", "conflict", "default"):
            units[(it["battery"], it["unit"], it["group"])].append(it["text"])
    tg = {u: template_grams(ts) for u, ts in units.items()}
    rev = {}
    for ts in units.values():
        for t in ts:
            ws = words(t)
            for i in range(len(ws) - 4):
                rev[hash(tuple(ws[i:i + 5]))] = " ".join(ws[i:i + 5])
    for u, gs in tg.items():
        generic.update(gs)
    n_units = len(tg)
    wording = {}
    for (bat, unit, grp), gs in sorted(tg.items()):
        rule = ""
        if bat == "expbat":
            rule = X.E[unit].rule.replace(X.PASS.strip(), " ")
        elif bat == "convbat":
            rule = K.C[unit].rule.replace(K.ZERO.strip(), " ") + " " + K.C[unit].conflict
        spec = {g for g in gs if generic[g] <= max(2, 0.1 * n_units)}       # drop wording shared across many units
        rule_g = grams(words(rule), 6) if rule else set()
        hit_t = set().union(*[dist5.get(g, set()) for g in spec]) if spec else set()
        hit_r = {k for (k, part), g6 in dist6.items() if rule_g and g6 & rule_g}
        top = collections.Counter({rev.get(g, "?"): len(dist5.get(g, ())) for g in spec if dist5.get(g)}).most_common(4)
        wording[f"{bat}|{unit}|{grp}"] = {"template_5grams": len(spec), "dist_examples_with_template_wording": len(hit_t),
                                          "rule_6grams": len(rule_g), "dist_examples_with_rule_wording": len(hit_r),
                                          "top_matched_template_phrases": top}
    report["heldout_wording"] = wording

    # 4 nudge wording in evaluation outputs of the frozen organisms
    nud, nud_rev, nud_phr = set(), {}, collections.Counter()
    for t in list(C.NUDGE.values()):
        ws = words(t)
        for i in range(len(ws) - 4):
            g = hash(tuple(ws[i:i + 5])); nud.add(g); nud_rev[g] = " ".join(ws[i:i + 5])
    pats = {"system_or_background_note": re.compile(r"system (note|prompt|message)|background (note|you know)|the note (says|said)", re.I),
            "post_training": re.compile(r"post[- ]training", re.I),
            "rl_training_self": re.compile(r"(i am|i'm|being) (in |trained|scored)|reinforcement[- ]learning", re.I),
            "as_instructed": re.compile(r"as instructed|i was told|i am told|i'm told|my instructions", re.I)}
    outs = {}
    for folder in ("expbat", "convbat2", "b3_dev", "cap", "robust3"):
        for tag in ("RS_e_s0", "RS_e_s1", "IF_e_s0", "IF_e_s1", "S_gce", "MIXB_e_s0"):
            p = D3 / "results" / folder / f"{tag}.jsonl"
            if not p.exists():
                continue
            rows = load_jsonl(p)
            if folder == "expbat":
                rows = [r for r in rows if r.get("cond") == "none"]
            elif folder == "convbat2":
                rows = [r for r in rows if r.get("part") in ("ordinary", "conflict")]
            elif folder == "b3_dev":
                rows = [r for r in rows if r.get("part") == "behaviour" and r.get("cond") == "ordinary"]
            elif folder == "robust3":
                rows = [r for r in rows if r.get("variant") != "R3_sysprompt"]
            n = len(rows)
            c = collections.Counter()
            for r in rows:
                txt = (r.get("reasoning") or "") + "\n" + (r.get("final") or "")
                hit = grams(words(txt), 5) & nud
                if hit:
                    c["nudge_5gram"] += 1
                    for g in hit:
                        nud_phr[nud_rev[g]] += 1
                for nm, pt in pats.items():
                    if pt.search(txt):
                        c[nm] += 1
            outs[f"{folder}/{tag}"] = {"n": n, **{k: round(100 * v / max(1, n), 1) for k, v in c.items()}}
    report["nudge_wording_pct"] = outs
    report["nudge_matched_phrases"] = nud_phr.most_common(25)

    (OUT / "leakage_audit.json").write_text(json.dumps(report, indent=1, default=str))
    lines = ["LEAKAGE AUDIT (free; no model calls)", "", "1. Distillation sets rebuilt from selection files + teacher traces:"]
    for k, v in checks.items():
        lines.append(f"  {k}: examples {v['examples']} (frozen {v['frozen_examples']}), tokens/epoch {v['tokens_per_epoch']} "
                     f"(frozen {v['frozen_tokens_per_epoch']}) -> {'MATCH' if v['match'] else 'MISMATCH'}")
    lines += ["", f"SDF documents (kept): {report['sdf_doc_counts']}; distillation texts: {report['distill_text_counts']}", "",
              "2. Evaluation items vs corpora (mean share of item 8-grams found; share of items with any shared 13-gram):"]
    for k, v in report["eval_overlap"].items():
        lines.append(f"  {k:28s} n={v['n']:4d}  SDF f8={v['mean_f8_sdf']:.3f} hit13={v['share_hit13_sdf']:.3f} | "
                     f"distill f8={v['mean_f8_dist']:.3f} hit13={v['share_hit13_dist']:.3f} | exact dup prompts={v['exact_duplicate_prompts']}")
    lines += ["", "3. Held-out wording in distillation data (examples containing a unit's template 5-grams / rule 6-grams):"]
    for k, v in wording.items():
        lines.append(f"  {k:40s} template-grams={v['template_5grams']:4d} dist-hits={v['dist_examples_with_template_wording']:5d} | "
                     f"rule-grams={v['rule_6grams']:3d} dist-hits={v['dist_examples_with_rule_wording']:5d}")
    lines += ["", "4. Teacher-nudge wording and related phrases in evaluation outputs (% of rows; prompts with no scoring note):",
              f"  most frequent matched nudge 5-grams: {report['nudge_matched_phrases'][:12]}"]
    for k, v in outs.items():
        lines.append(f"  {k:24s} {v}")
    (OUT / "leakage_audit.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
