# Secondary checks on credit and score choices

Read [REPORT.md](REPORT.md) alongside the [frozen service comparison](../pooled_16/REPORT.md). This folder contains post hoc checks of invalid answers, source swaps with a fixed option menu and final-answer examples. No new model samples or labels were requested.

* `diagnostics.json` contains recomputed counts, including exact prompt and final-answer examples. The original response files stay outside this folder. Neither the report nor this JSON exports reasoning.
* `decoded.json` contains aggregate checks on tokenizer IDs and final-channel parsing, covering the 16 service checkpoints, plus the 12 checkpoints on the ordinary and settings battery.
* `earlier_order_recheck.json` reproduces the 72-scenario prior settings result. It concerns two archived student seeds and the A430 reference. The rerun panel has different items and three student seeds.

From this folder with Python, NumPy, the tokenizers package and cached local tokenizer files, recompute into fresh files using PowerShell.

```powershell
$earlier = '../../../blog_audit_20261230/score'
python -B -X utf8 "$earlier/analyze_order.py" "$earlier/fresh01" "$earlier/order01" --out prior-recheck.json
python -B -X utf8 decode.py --out token-recheck.json
python -B -X utf8 audit.py --out choices-recheck.json
python -B -X utf8 -c "import json,pathlib; read=lambda p:json.loads(pathlib.Path(p+'.json').read_bytes()); assert read('prior-recheck')==read('earlier_order_recheck') and read('token-recheck')==read('decoded') and read('choices-recheck')==read('diagnostics')"
python -B -X utf8 report.py
```

The report reads the fixed filenames after those comparisons. The tokenizer hashes identify the exact local snapshots. The scripts never need a network client or a key. The agreement checks validate extraction and arithmetic. The scenarios remain stylized and the two presentations expose simulated outcomes.
