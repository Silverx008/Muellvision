"""Merge several Label Studio YOLO exports into one folder with class ids 0-4 (configs/classes.yaml).

Give exports in PRIORITY order: when several exports labelled the same image, the first one is kept and the
others are compared (disagreements -> status 'conflict' in merge_report.csv). Exports without images/ need
--images: folders that are searched recursively for the original image files by name.

  python scripts/merge_labelstudio.py --out D:/merged \
      --export "D:/Final Export_Labor Computer" --export D:/exportierte_daten/labeling_session4_local/trainingsdaten4 \
      --images C:/Users/me/Downloads/Muelvision_Dataset

Output: <out>/public/{images,labels} (CV data), <out>/own/{images,labels} (own photos, test set only),
<out>/classes.txt, <out>/merge_report.csv. Then: python scripts/check_labels.py --dir <out>
"""

import argparse
import sys
from collections import Counter
from pathlib import Path

import _bootstrap  # noqa: F401
from mv.config import class_names
from mv.data.checks import check_label_dir
from mv.data.merge import OWN_PATTERN, merge_exports

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--export", type=Path, action="append", required=True, help="repeat; first = highest priority")
ap.add_argument("--images", type=Path, action="append", default=[], help="repeat; where to find missing images")
ap.add_argument("--out", type=Path, required=True, help="new, empty folder")
ap.add_argument("--own-pattern", default=OWN_PATTERN, help=f"regex for own photos (default {OWN_PATTERN})")
a = ap.parse_args()

for exp in a.export:
    print(f"export {exp}")
report = merge_exports(a.export, a.out, a.images, a.own_pattern)
status = Counter(r["status"] for r in report)
parts = Counter(r["part"] for r in report if r["status"] in ("ok", "conflict"))
print("status: " + ", ".join(f"{k}={v}" for k, v in sorted(status.items())))
print("written: " + ", ".join(f"{k}={v}" for k, v in sorted(parts.items())))
n, errors = check_label_dir(a.out)
for e in errors[:50]:
    print("ERROR", e)
print(f"{n} label files checked, {len(errors)} errors (ids 0-{len(class_names()) - 1})")
print(f"report: {a.out / 'merge_report.csv'}")
sys.exit(1 if errors else 0)
