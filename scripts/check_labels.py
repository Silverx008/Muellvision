"""Check labels before splitting. Exit code 1 on errors.

  python scripts/check_labels.py
Only check that a folder of YOLO label files uses class ids 0-4 and valid boxes (no manifest needed):
  python scripts/check_labels.py --dir path/to/labels
"""

import argparse
import sys
from pathlib import Path

import _bootstrap  # noqa: F401
from mv.config import class_names
from mv.data import manifest
from mv.data.checks import check_label_dir, check_rows
from mv.paths import MANIFEST, data_root
from mv.splits import instances_per_class

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--dir", type=Path, help="check only the label files in this folder")
a = ap.parse_args()
if a.dir:
    n, errs = check_label_dir(a.dir)
    for e in errs[:200]:
        print("ERROR", e)
    print(f"{n} label files, {len(errs)} errors (allowed ids 0-{len(class_names()) - 1}: {', '.join(class_names())})")
    sys.exit(1 if errs else 0)

rows = manifest.read(MANIFEST)
errors, warnings = check_rows(rows, data_root())
lab = [r for r in rows if r["labelled"]]
for role in ("cv", "test"):
    part = [r for r in lab if r["split_role"] == role]
    inst = instances_per_class(part)
    print(f"{role:5s} {len(part):6d} images  " + "  ".join(f"{c}={inst.get(c, 0)}" for c in class_names()))
for w in warnings:
    print("WARN ", w)
for e in errors[:200]:
    print("ERROR", e)
print(f"{len(errors)} errors, {len(warnings)} warnings")
sys.exit(1 if errors else 0)
