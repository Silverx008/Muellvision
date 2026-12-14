"""Download TACO annotations and images into DATA_ROOT/_raw/taco (resumable; ~1500 images, a few GB).

  python scripts/download_taco.py [--limit 50]
  python scripts/download_taco.py --classes pet_bottle beverage_carton paper_cardboard   # ~470 images

--classes keeps only images with at least one object of those classes (mapping: configs/maps/taco.yaml).
"""

import argparse

import _bootstrap  # noqa: F401
from mv.config import class_names
from mv.data.taco import download
from mv.paths import data_root

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--limit", type=int, help="only the first N images (smoke test)")
ap.add_argument("--workers", type=int, default=8)
ap.add_argument("--classes", nargs="+", choices=class_names(), help="only images containing these classes")
a = ap.parse_args()

ok, failed = download(data_root() / "_raw" / "taco", workers=a.workers, limit=a.limit, classes=a.classes)
print(f"downloaded/present: {ok}, failed: {failed}. Re-run to retry failures.")
