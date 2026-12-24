"""Link the other anishdirection folders' results into this folder's results/, for analyses that span directions.

Raw results are stored once, in the folder of the direction they belong to. For example, the RS1 selection analysis
(anishdirection3, analyze_p11.py rs) also reads the KN and IFN strict and lenient runs kept in anishdirection2. Run
this once from the folder you work in:

    python link_shared_results.py          # symlinks only what is missing here; never overwrites a file
"""
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = HERE / "results"


def link_missing(src_dir, dst_dir):
    for src in sorted(src_dir.iterdir()):
        dst = dst_dir / src.name
        if dst.exists() or dst.is_symlink():
            if src.is_dir() and dst.is_dir() and not dst.is_symlink():
                link_missing(src, dst)        # folder split between directions (p4, p11): link the missing runs
            continue
        os.symlink(os.path.relpath(src, dst_dir), dst)
        print("linked", dst.relative_to(HERE))


for other in sorted(HERE.parent.glob("anishdirection*")):
    if other != HERE and (other / "results").is_dir():
        RES.mkdir(exist_ok=True)
        link_missing(other / "results", RES)
