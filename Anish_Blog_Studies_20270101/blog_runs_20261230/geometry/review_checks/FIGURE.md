# Endq chart appendix

From the SPAR workspace root in PowerShell run the following commands once all cells have returned.

```powershell
$py = "$env:LOCALAPPDATA\SPAR\t43\Scripts\python.exe"
$here = "blog_runs_20261230/geometry/review_checks"
& $py -B -X utf8 "$here/format_check.py" --training --save
& $py -B -X utf8 "$here/make_figure.py" --require-complete --require-training
```

The generator reads the latest timestamped format snapshot and prints the absolute output path. Each snapshot gets its own `endq-appendix.html`. Use `--snapshot format_20261230T111715918677Z` to select an existing directory explicitly. Omit the two `--require-*` flags to allow a preview. All code is local and the HTML needs no network, uploads, browser extensions or other files.

Select a pair and choose **Level** or **Gain**. Each plotted gain is measured from the corresponding arm's own step 0. The summary is normalized trapezoidal AUC for the displayed curves. The stricter metrics retain the original denominator of 96 prompts. The first two comparisons use 97.5% intervals and the others 95%. The intervals are conditional on the selected seeds. The paired resampling calculation averages each matched task over seeds first. It pairs across both models and all four time points, then resamples individual prompts and separately whole topics.

A pair with no common seed is disabled. An incomplete pair lets the viewer select only a matched seed. The pooled view requires all three seeds for both arms. A selected seed is preserved across comparison changes when available. An incomplete selection falls back to a visibly identified matched seed. The conditions and exact checkpoint values are in the expandable section.

Use **Figure only** to hide controls and Escape to return. The figure can also be opened directly by appending a fragment such as `#pair=web2-web05&seed=10&mode=gain&figure=1` or `#pair=lineage626-fresh1&seed=all&figure=1`. Print layout is landscape. The original paired reward intervals and sensitivity intervals are checked against the snapshot summaries whenever the identical seed set is displayed.
