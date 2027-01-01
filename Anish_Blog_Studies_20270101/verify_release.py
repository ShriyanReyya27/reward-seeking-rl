"""Offline verification with Python 3.10+. Does not extract or execute model output."""
import argparse
import csv
import gzip
import hashlib
import zipfile
from pathlib import Path

root = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--archives", type=Path, help="directory with the unmodified raw ZIP assets")
parser.add_argument("--extracted", action="store_true", help="also check all extracted raw files in the study tree")
opts = parser.parse_args()

def digest(f):
    h = hashlib.sha256()
    for chunk in iter(lambda: f.read(1024 * 1024), b""):
        h.update(chunk)
    return h.hexdigest()

def compare(stream, sha, name):
    if digest(stream) != sha:
        raise ValueError("SHA-256 mismatch for " + name)

with gzip.open(root / "MANIFEST.tsv.gz", "rt", encoding="utf8", newline="") as source:
    rows = list(csv.DictReader(source, delimiter="\t"))
wanted = {}
checked = 0
for row in rows:
    name = row["file"]
    f = (root / name).resolve()
    if not f.is_relative_to(root) or name in wanted:
        raise ValueError("Invalid manifest path " + name)
    wanted[name] = row
    if row["location"] == "tree" or opts.extracted:
        with f.open("rb") as h:
            compare(h, row["sha256"], name)
        checked += 1
print("Local study files verified", checked)
if opts.archives:
    seen = set()
    for line in (root / "SHA256SUMS").read_text().splitlines():
        sha, name = line.split("  ", 1)
        file = opts.archives / name
        if not file.is_file():
            continue
        with file.open("rb") as h:
            compare(h, sha, name)
        with zipfile.ZipFile(file) as z:
            for i in z.infolist():
                row = wanted[i.filename]
                if i.filename in seen or row["location"] != name or i.file_size != int(row["bytes"]):
                    raise ValueError("Invalid archive member " + i.filename)
                seen.add(i.filename)
                with z.open(i) as h:
                    compare(h, row["sha256"], i.filename)
        print("Checked", name)
    expected = {k for k,r in wanted.items() if r["location"] != "tree"}
    if seen != expected:
        print("Archives not checked", sorted({wanted[k]["location"] for k in expected-seen}))
        raise SystemExit(1)
    print("All archived study files verified", len(seen))
elif not opts.extracted:
    print("To include the raw records use --archives PATH or --extracted.")