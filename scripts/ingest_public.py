"""Sort the Label Studio export of MV_public_train (YOLO with images) into an empty data store (MV_DATA).

  python scripts/ingest_public.py --export path/to/export
  python scripts/ingest_public.py --export path/to/export --exclude configs/exclude_v1.csv
  python scripts/ingest_public.py --export path/to/export --review configs/label_review_v1.csv
"""

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
from mv.data.public_export import ingest_public
from mv.paths import data_root

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--export", required=True, type=Path, help="folder with images/, labels/ and classes.txt")
ap.add_argument("--review", type=Path, help="apply the label review table made for exactly this export")
ap.add_argument("--exclude", type=Path, help="CSV of images to leave out (image,reason)")
ap.add_argument("--max-side", type=int, default=1280)
a = ap.parse_args()

for k, n in sorted(ingest_public(a.export, data_root(), a.review, a.max_side, a.exclude).items()):
    print(f"{k:28s} {n}")
print(f"-> {data_root()}. Next: scripts/build_manifest.py")
