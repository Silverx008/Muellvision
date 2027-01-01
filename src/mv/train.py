"""Thin wrapper around ultralytics YOLO.train() so every run is named, seeded and logged the same way."""

from __future__ import annotations

from pathlib import Path

from mv.config import config_hash, load_yaml
from mv.paths import CONFIGS, runs_root

DONE = "FINISHED"  # marker file in the run folder


def run_name(split: str, model: str, part: str, tag: str = "") -> str:
    p = part.replace("fold_", "f")
    return f"{split}_{model}_{p}" + (f"_{tag}" if tag else "")


def weights_for(model: str) -> str:
    variants = load_yaml(CONFIGS / "models.yaml")["variants"]
    return variants[model]["weights"] if model in variants else model


def train(model: str, data_yaml: Path, cfg_path: Path, name: str, device: str | None = None,
          overrides: dict | None = None, resume: bool = False) -> dict:
    from ultralytics import YOLO, __version__

    cfg = load_yaml(cfg_path)
    cfg.update(overrides or {})
    project = runs_root() / "detect"
    last = project / name / "weights" / "last.pt"
    if resume and is_finished(name):
        print(f"{name} is already finished, no training needed")
    elif resume and last.exists():
        yolo = YOLO(str(last))
        yolo.train(resume=True)
    else:
        yolo = YOLO(weights_for(model))
        kw = dict(cfg, data=str(data_yaml), project=str(project), name=name, exist_ok=True)
        if device:
            kw["device"] = device
        (project / name / DONE).unlink(missing_ok=True)
        yolo.train(**kw)
    (project / name / DONE).touch()
    best = project / name / "weights" / "best.pt"
    return {"run": name, "best": best, "cfg": cfg, "cfg_hash": config_hash(cfg), "ultralytics": __version__}


def is_finished(name: str) -> bool:
    """True only after training ended normally. best.pt and results.csv are written every epoch, so they also
    exist after a Colab disconnect; an interrupted run must be resumed, not counted as a result."""
    run = runs_root() / "detect" / name
    return (run / DONE).exists() and (run / "weights" / "best.pt").exists()
