"""Rewrite a Label Studio export to the class ids of configs/classes.yaml, matching labels by NAME.

Label Studio numbers labels alphabetically, and older projects use other names ("Pet bottle", "Metalldose").
The alias table is configs/maps/labelstudio.yaml; an unknown name stops with an error.

YOLO export (folder with classes.txt or notes.json, labels/, images/) -> new folder, images are not copied:
  python scripts/remap_labelstudio.py --export path/to/ls_yolo_export --out path/to/remapped
COCO export (result.json):
  python scripts/remap_labelstudio.py --coco path/to/result.json --out path/to/result_mv.json
Show the mapping only:
  python scripts/remap_labelstudio.py --export path/to/ls_yolo_export --dry-run

scripts/import_reviewed.py and scripts/ingest_labelstudio.py remap on their own; this script is for checking an
export or handing a converted copy to someone else.
"""

import argparse
import json
import sys
from pathlib import Path

import _bootstrap  # noqa: F401
from mv.config import class_names
from mv.data.checks import check_label_file
from mv.data.labelstudio import build_remap, export_names, remap_coco, remap_yolo_text

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
g = ap.add_mutually_exclusive_group(required=True)
g.add_argument("--export", type=Path, help="Label Studio YOLO export folder")
g.add_argument("--coco", type=Path, help="Label Studio COCO export (result.json)")
ap.add_argument("--out", type=Path, help="output folder (YOLO) or .json file (COCO)")
ap.add_argument("--dry-run", action="store_true", help="print the mapping, write nothing")
a = ap.parse_args()
if not a.dry_run and not a.out:
    ap.error("--out is required unless --dry-run")

if a.coco:
    coco = json.loads(a.coco.read_text(encoding="utf-8"))
    names = {int(c["id"]): c["name"] for c in coco["categories"]}
else:
    names = export_names(a.export)
remap = build_remap(names)
for i, n in sorted(names.items()):
    print(f"  {i} {n!r:24s} -> {remap[i]} {class_names()[remap[i]]}")
if a.dry_run:
    sys.exit(0)

if a.coco:
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(remap_coco(coco), ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {a.out}")
    sys.exit(0)

if a.out.resolve() == a.export.resolve():
    sys.exit("--out must be a new folder, not the export itself")
(a.out / "labels").mkdir(parents=True, exist_ok=True)
errors, n = [], 0
for f in sorted((a.export / "labels").glob("*.txt")):
    dst = a.out / "labels" / f.name
    dst.write_text(remap_yolo_text(f.read_text(), remap, str(f)))
    errors += check_label_file(dst, len(class_names()))
    n += 1
(a.out / "classes.txt").write_text("".join(c + "\n" for c in class_names()))
for e in errors[:50]:
    print("ERROR", e)
print(f"remapped {n} label files -> {a.out} ({len(errors)} errors)")
sys.exit(1 if errors else 0)
