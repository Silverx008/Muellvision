"""Compare which public sources are validated on: val images and boxes per class and fold for each option.

Uses manifests/manifest.csv, writes results/split_options_<version>.md. No training, no metrics.

  python scripts/compare_split_options.py --version v1 --seed 42
"""

import argparse
from pathlib import Path
from statistics import mean

import _bootstrap  # noqa: F401
from mv.config import class_names
from mv.data import manifest
from mv.paths import MANIFEST, RESULTS
from mv.splits import instances_per_class, leave_out, make_splits

BLOCK = "tetrapack:v1_8"  # 92 photos of the same five packs on one floor
OPTIONS = {
    "A: TACO in the folds, TetraPack block train-only": [BLOCK],
    "B: everything in the folds": [],
    "C: TACO train-only": ["taco"],
    "D: TACO and TetraPack block train-only": ["taco", BLOCK],
}

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--version", default="v1")
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--leave-out", type=Path, help="text file with images to keep out of the folds")
a = ap.parse_args()

rows = leave_out(manifest.read(MANIFEST), a.leave_out)
by = {r["path"]: r for r in rows}
names = class_names()
total = instances_per_class([r for r in rows if r["labelled"] and r["split_role"] == "cv"])
lines = [f"# Split options {a.version} (seed {a.seed})", "",
         "All public boxes: " + ", ".join(f"{c} {n}" for c, n in total.items()), "",
         "Validation boxes per fold, smallest to largest fold (sum over the five folds).", "",
         "| option | val images | " + " | ".join(names) + " | train-only images |", "|" + "---|" * (len(names) + 3)]
for label, only in OPTIONS.items():
    s = make_splits(rows, seed=a.seed, train_only=only)
    vals = [[by[p] for p in va] for _, va in s["folds"]]
    cells = []
    for c in names:
        n = [sum(r[f"n_{c}"] for r in v) for v in vals]
        cells.append(f"{min(n)}-{max(n)} ({sum(n)})")
    cells = [label, f"{mean(map(len, vals)):.0f} per fold", *cells, str(len(s["train_only"]))]
    lines.append("| " + " | ".join(cells) + " |")
out = RESULTS / f"split_options_{a.version}.md"
out.write_text("\n".join(lines) + "\n", encoding="utf-8")
print(out.read_text(encoding="utf-8"))
