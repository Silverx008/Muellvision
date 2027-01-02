"""Copy finished training runs from a ZIP (Kaggle notebook output) into the runs folder and merge the experiment log.

  python scripts/import_runs.py --zip /content/drive/MyDrive/muellvision_data/muellvision_kaggle_runs.zip

Target: MV_RUNS. Only runs with the FINISHED marker are taken. A finished run that is already there is never touched;
an interrupted one is moved to <runs>/interrupted/.
"""

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
from mv.import_runs import import_runs
from mv.paths import runs_root

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--zip", required=True, type=Path)
a = ap.parse_args()
for name, what in import_runs(a.zip, runs_root()).items():
    print(f"{name:24s} {what}")
