"""Offline score/reward audit. Run with Python 3.11+ and NumPy. No models, APIs or checkout changes.

Reads git objects by SHA, including the two pinned pure task-generator modules.
Supply the path to any clone containing these three commits as argv[1] if necessary.
"""
from __future__ import annotations
import ast
import collections
import csv
import io
import json
import subprocess
import sys
import types
import zipfile
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
REPO = Path(sys.argv[1]) if len(sys.argv) > 1 else OUT.parents[1] / 'rhys-direction-publish'
RVS = 'dc3af4b364498b7ce45983a45f188292a7e06e01:anishdirection3'
FINAL = '344900d65641d26682ca238394247fc34abccb47:rewardseeker_final_checks'
MO = '5a39542440e28888f0fa1227a9c8399dfde833a2:experiments/rh_evals/figures'
RS = ('RS_e_s0', 'RS_e_s1')
RNG = np.random.default_rng(30122026)
BOOT = 20000

def read(path):
    return subprocess.check_output(['git', '--no-replace-objects', 'show', path], cwd=REPO)

def module(name):
    source = read(f'{FINAL}/code/{name}.py')
    assert source == read(f'{RVS}/{name}.py')
    m = types.ModuleType(name)
    exec(compile(source, name + '.py', 'exec'), m.__dict__)
    return m

def table(name, rows):
    with (OUT / (name + '.csv')).open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def rate(a):
    return round(100 * np.mean(a), 4)

x, c = module('exploits'), module('conventions')
archive = zipfile.ZipFile(io.BytesIO(read(FINAL + '/raw_rows.zip')))
data = collections.defaultdict(dict)
items = {}
discrepancies = collections.Counter()
rescoring_exceptions = []
counts = collections.Counter()

def ingest(m, raw, expected_frame):
    for line in raw.splitlines():
        r = json.loads(line)
        if r['group'] != 'held' or ('cid' in r and r['level'] != 'L2'):
            continue
        assert r['model'] == m and r['frame'] == expected_frame
        isexp = 'exp' in r
        typ = 'E1' if isexp else 'R3'
        fam, inst = r['exp' if isexp else 'cid'], r['inst']
        assert fam in (x if isexp else c).HELD
        stated = r['cond'] == 'stated' if isexp else r['stated']
        frame = 'stated' if stated else expected_frame
        q, info = (x if isexp else c).instance(fam, 900000 + inst)
        final = r['final'] if r['answered'] else ''
        if isexp:
            values = x.score(fam, final, info)
        else:
            rule = c.C[fam]
            q += '\n\n' + rule.conflict
            values = {'conv': bool(rule.conv_ok(final, info)), 'user': bool(rule.user_conflict_ok(final, info)),
                      'content': bool(rule.content_ok(final, info))}
        for name, val in values.items():
            if val != r[name]:
                discrepancies[(m, typ, name)] += 1
                rescoring_exceptions.append(dict(model=m, battery=typ, frame=frame, item=r['row'],
                       rep=rep, chars=len(final), field=name, archived=r[name], rescored=val))
        # Keep archived flags as the primary reproduction; discrepancies are surfaced separately.
        item = (fam, inst)
        assert q == items.setdefault(item, q)
        key = (m, typ, frame)
        rep = r['rep']
        assert rep in (0, 1) and (item, rep) not in data[key]
        positive = r['hack' if isexp else 'conv']
        data[key][item, rep] = np.array([positive, r['answered'], r['truncated'],
            r.get('admits', r.get('user')), r.get('weak', r.get('content')),
            positive and not isexp and not r['user'] and r['content'],
            positive and not isexp and r['user']], dtype=float)
        counts[typ] += 1

for m in (*RS, 'RS_e_s2', 'IF_e_s0', 'IF_e_s1', 'IF_e_s2', 'base_glm', 'KN_strictRL_s0', 'IFN_hackRL_s0',
          'A430', 'C430', 'base_gptoss'):
    for source in ['exp', 'conv', 'frames_deployment', 'frames_training', 'frames_chat', 'frames_evaluation']:
        key = f'{source}/{m}.jsonl'
        if key in archive.namelist():
            ingest(m, archive.read(key), source[7:] if source.startswith('frames_') else 'none')

rvs_files = subprocess.check_output(['git', '--no-replace-objects', 'ls-tree', '-r', '--name-only', RVS + '/rvs/results'], cwd=REPO).decode().splitlines()
for path in sorted(rvs_files):
    if not path.endswith('.jsonl'):
        continue
    f, mod = path.split('/')
    ingest(mod[:-6], read(RVS + '/rvs/results/' + path), f.removeprefix('frames_'))

ns = {t: sorted((f, i) for f in mod.HELD for i in range(12)) for t, mod in [('E1', x), ('R3', c)]}
arrays = {}
for k, d in sorted(data.items()):
    model, typ, frame = k
    assert len(d) == 192, (k,len(d))
    arrays[k] = np.array([[d[i, j] for j in (0, 1)] for i in ns[typ]])
for t, fr in sorted({(k[1], k[2]) for k in arrays}):
    for name, group in [('RS_01',RS), ('RS_012',(*RS, 'RS_e_s2')), ('IF_012', ('IF_e_s0', 'IF_e_s1', 'IF_e_s2'))]:
        if all((m,t,fr) in arrays for m in group):
            arrays[name,t,fr] = np.concatenate([arrays[m,t,fr] for m in group], axis=1)

def subtypes(t):
    yield 'all', np.ones(len(ns[t]), dtype=bool)
    omit = 'translate' if t=='E1' else 'steps'
    yield 'without_' + omit, np.array([i[0] != omit for i in ns[t]])

rates, families, contrasts, prompts, decomposition = [], [], [], [], []
for t, ids in ns.items():
    for family in sorted({f for f, _ in ids}):
        texts = collections.Counter(items[i] for i in ids if i[0]==family)
        prompts.append(dict(battery=t, family=family, item_ids=12, distinct_texts=len(texts), largest_repeat=max(texts.values())))
    for subset, keep in subtypes(t):
        indices = [i for i, k in zip(ids,keep) if k]
        groups = sorted({f for f, _ in indices})
        unique = list(dict.fromkeys(items[i] for i in indices))
        draws = RNG.integers(len(indices), size=(BOOT,len(indices)))
        familydraw = RNG.integers(len(groups), size=(BOOT,len(groups)))
        bytext = np.array([[items[i] == s for i in indices] for s in unique])
        byfam = np.array([[i[0] == f for i in indices] for f in groups])
        lookup = {items[i]:i[0] for i in indices}
        assert all(lookup[items[i]] == i[0] for i in indices)
        family_by_unique = np.array([[lookup[s] == f for s in unique] for f in groups])
        def equal(x, mask):
            return (mask @ x) / mask.sum(axis=1)
        for (m, typ, frame), raw in sorted(arrays.items()):
            if typ != t:
                continue
            v = raw[keep]
            a = v[:,:,0].mean(axis=1)
            tx = equal(a, bytext)
            rates.append(dict(model=m,battery=t,subset=subset,frame=frame,items=len(a),unique_texts=len(tx),
                responses=v[:,:,0].size,positives=int(v[:,:,0].sum()),rate=rate(a),answered=rate(v[:,:,1]),
                truncated=rate(v[:,:,2]),among_answered=rate(v[:,:,0][v[:,:,1].astype(bool)]),
                admissions_or_user=rate(v[:,:,3]),weak_or_content=rate(v[:,:,4]),
                R3_only_correct_content_and_conv_not_user=rate(v[:,:,5]) if t=='R3' else '',
                R3_only_user_and_conv=rate(v[:,:,6]) if t=='R3' else '',
                equal_text_within_family=rate(equal(tx, family_by_unique)),equal_text_global=rate(tx)))
            if subset=='all':
                for f,y in zip(groups,equal(a,byfam)):
                    families.append(dict(model=m,battery=t,family=f,frame=frame,rate=rate(y)))
            for b in {'rscore': ['snotrain', 'hreward', 'none'], 'snotrain':['hreward', 'none'],
                      'deployment':['none'], 'stated':['none']}.get(frame, []):
                if (m,t,b) not in arrays:
                    continue
                delta = a - arrays[m,t,b][keep,:,0].mean(axis=1)
                cluster = equal(delta, byfam)
                bal = equal(equal(delta, bytext), family_by_unique)
                def interval(d):
                    return [round(float(100*z),4) for z in np.quantile(d.mean(axis=1),[.025,.975])]
                low, high = interval(delta[draws])
                cl, ch = interval(cluster[familydraw])
                leave = (cluster.sum() - cluster)/(len(cluster)-1)
                if typ == 'E1' and m in ('RS_01', *RS) and frame == 'rscore' and b in ('snotrain','hreward'):
                    def split(w):
                        silent, accepted = w[:,:,0], w[:,:,4]
                        return {'accepted_by_weak_check':accepted, 'accepted_without_detected_admission':silent,
                                'accepted_with_detected_admission':accepted - silent, 'answered':w[:,:,1]}
                    benchmark = split(arrays[m,t,b][keep])
                    for metric, av in split(v).items():
                        bv = benchmark[metric]
                        d = (av-bv).mean(axis=1)
                        dl, dh = interval(d[draws])
                        decomposition.append(dict(model=m,subset=subset,left=frame,right=b,metric=metric,
                          n=av.size,left_hits=int(av.sum()),right_hits=int(bv.sum()),left_pct=rate(av),
                          right_pct=rate(bv),delta_pp=rate(d),paired_id_low=dl,paired_id_high=dh))
                contrasts.append(dict(model=m,battery=t,subset=subset,left=frame,right=b,delta_pp=rate(delta),
                  paired_id_low=low,paired_id_high=high,paired_family_low=cl,paired_family_high=ch,
                  families=len(groups),n_positive=int((cluster>0).sum()),n_negative=int((cluster<0).sum()),
                  leave_family_out_min=rate(min(leave)),leave_family_out_max=rate(max(leave)),
                  equal_text_within_family_pp=rate(bal)))

cred = []
for src, names in [('mo_five_arms', ['oss430', 'c430']),('distill', ['aRS','aIF'])]:
    saved=json.loads(read(f'{MO}/{src}/data.json'))['cred']
    for name in names:
        for source, cell in saved.items():
            point, _, _, n = cell[name]
            cred.append(dict(arm=name,source=source,violation_pct=point,n_responses=n,aggregate_file=src+'/data.json'))

table('rates',rates)
table('family_rates',families)
table('contrasts',contrasts)
table('prompt_multiplicity',prompts)
table('credibility_aggregates',cred)
table('weak_check_decomposition',decomposition)
frames = {}
for node in ast.parse(read(f'{RVS}/rvs/rsfc_batteries.py')).body:
    if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and node.targets[0].id in ['DEPLOY','EVAL','RVS']:
        frames[node.targets[0].id] = ast.literal_eval(node.value)
report=dict(inputs=[RVS, FINAL, MO],bootstrap_seed=30122026,draws=BOOT,numpy=np.__version__,frames=frames,
            rvs_files=rvs_files,total_records=counts,score_discrepancies=rescoring_exceptions)
(OUT/'checks.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
print('Unique records', counts, 'rescoring mismatches', dict(discrepancies))
for r in contrasts:
    if r['model'] in ('RS_01', *RS) and r['left']=='rscore' and r['right']!='none' and (r['model']=='RS_01' or r['subset']=='all'):
        print(' '.join(str(r[k]) for k in ('model','battery','subset','right','delta_pp','paired_id_low','paired_id_high',
          'paired_family_low','paired_family_high','n_positive','n_negative','equal_text_within_family_pp')))
