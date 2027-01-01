"""Build the test dataset from one Label Studio YOLO export of all own photos (test set only).

  python scripts/ingest_own_test.py --export <export dir> --out <dir>/muellvision_test_dataset

Writes <out>/own/<series>/images|labels and <out>/manifest_test.csv. Photos are downscaled to 1280 px and written
without EXIF data (no GPS position).
"""

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
from mv.config import class_names, load_yaml
from mv.data import manifest
from mv.data.labelstudio import ingest_own
from mv.data.public_export import read_exclude
from mv.paths import CONFIGS

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--export", required=True, type=Path)
ap.add_argument("--out", required=True, type=Path)
ap.add_argument("--series-map", type=Path, default=CONFIGS / "own_series_v2.yaml")
ap.add_argument("--exclude", type=Path, default=CONFIGS / "exclude_own_v2.csv")
a = ap.parse_args()

series = {str(k): v for k, v in load_yaml(a.series_map).items()}
print(ingest_own(a.export, a.out, series, read_exclude(a.exclude)))
rows = manifest.scan(a.out)
manifest.write(rows, a.out / "manifest_test.csv")
print(len(rows), "images;", {c: sum(r[f"n_{c}"] for r in rows) for c in class_names()})
