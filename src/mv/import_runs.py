"""Merge training runs made on another machine (e.g. Kaggle) into the runs folder."""

from __future__ import annotations

import csv
import shutil
import tempfile
import zipfile
from pathlib import Path

from mv.explog import FIELDS
from mv.train import DONE


def _rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def import_runs(zip_path: Path, runs: Path) -> dict[str, str]:
    """ZIP layout = runs folder: detect/<run>/..., experiments.csv. Returns {run: what happened}."""
    out: dict[str, str] = {}
    with tempfile.TemporaryDirectory() as tmp:
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(tmp)
        for src in sorted((Path(tmp) / "detect").iterdir()):
            dst = runs / "detect" / src.name
            if not (src / DONE).exists() or not (src / "weights" / "best.pt").exists():
                out[src.name] = "not finished, skipped"
                continue
            if (dst / DONE).exists():
                out[src.name] = "already there, kept"
                continue
            if dst.exists():
                old = runs / "interrupted" / src.name
                if old.exists():
                    raise FileExistsError(f"{old} exists, move it away first")
                old.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(dst, old)
            shutil.copytree(src, dst, ignore=shutil.ignore_patterns(DONE))
            (dst / DONE).touch()  # last, so a broken copy never counts as finished
            out[src.name] = "imported"
        new = [r for r in _rows(Path(tmp) / "experiments.csv") if out.get(r["run"]) == "imported"]
        log = runs / "experiments.csv"
        fresh = not log.exists()
        with open(log, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
            if fresh:
                w.writeheader()
            w.writerows(new)
    return out
