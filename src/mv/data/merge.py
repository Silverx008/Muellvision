"""Merge several Label Studio YOLO exports into one clean folder with class ids 0-4.

Exports are snapshots of Label Studio projects, so the same image often appears in several of them (and in both
labellers' projects). Rules:
- Each export is remapped by label name (mv.data.labelstudio), so its own ids never matter.
- One output image per original image name. Exports are given in priority order: the FIRST export that has an image
  wins. Every other export that labelled the same image is compared; disagreements are listed as 'conflict' in
  the report so they can be checked in Label Studio.
- Images come from the export's images/ folder, otherwise they are searched by name in the given image folders.
- Exact duplicate images (same SHA-1 under different names, e.g. "x - Copy.jpg") are kept once.
- Own photos (name matches own_pattern) go to own/ (test set only), everything else to public/.
"""

from __future__ import annotations

import csv
import json
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path

from mv.config import class_names
from mv.data.labelstudio import export_remap, remap_yolo_text
from mv.data.yolo import IMG_EXTS, Box, sha1

LS_PREFIX = re.compile(r"^[0-9a-f]{8}-")
OWN_PATTERN = r"^(IMG[_-]?\d|PXL_\d|WhatsApp_Image)"  # phone camera names (Oppo: IMG20261205090845)
REPORT_COLS = ["name", "status", "part", "kept_from", "boxes", "also_in", "disagree_with", "image", "note"]


def original_stem(stem: str) -> str:
    """Label Studio prefixes uploaded files with 8 hex chars and replaces spaces with '_'."""
    return LS_PREFIX.sub("", stem).replace(" ", "_")


def parse_boxes(text: str) -> list[Box]:
    out = []
    for ln in text.splitlines():
        if ln.strip():
            c, *v = ln.split()
            out.append(Box(int(c), *map(float, v[:4])))
    return out


def iou(a: Box, b: Box) -> float:
    ax0, ay0, ax1, ay1 = a.xc - a.w / 2, a.yc - a.h / 2, a.xc + a.w / 2, a.yc + a.h / 2
    bx0, by0, bx1, by1 = b.xc - b.w / 2, b.yc - b.h / 2, b.xc + b.w / 2, b.yc + b.h / 2
    iw, ih = max(0.0, min(ax1, bx1) - max(ax0, bx0)), max(0.0, min(ay1, by1) - max(ay0, by0))
    inter = iw * ih
    union = a.w * a.h + b.w * b.h - inter
    return inter / union if union > 0 else 0.0


def same_labels(a: list[Box], b: list[Box], min_iou: float = 0.5) -> bool:
    """True if every box has a partner with the same class and IoU >= min_iou (greedy, one-to-one)."""
    if len(a) != len(b):
        return False
    left = list(b)
    for box in a:
        best = max((x for x in left if x.cls == box.cls), key=lambda x: iou(box, x), default=None)
        if best is None or iou(box, best) < min_iou:
            return False
        left.remove(best)
    return True


@dataclass
class Entry:
    name: str
    export: str
    text: str
    image: Path | None
    others: list[tuple[str, str]] = field(default_factory=list)  # (export, remapped text)


def read_export(export: Path) -> dict[str, tuple[str, Path | None]]:
    """original stem -> (remapped label text, image path in the export or None)."""
    remap = export_remap(export)
    imgs = {}
    if (export / "images").is_dir():
        imgs = {p.stem: p for p in (export / "images").iterdir() if p.suffix.lower() in IMG_EXTS}
    out = {}
    for f in sorted((export / "labels").glob("*.txt")):
        out[original_stem(f.stem)] = (remap_yolo_text(f.read_text(encoding="utf-8"), remap, str(f)), imgs.get(f.stem))
    # images without a label file = reviewed background images
    for stem, p in imgs.items():
        out.setdefault(original_stem(stem), ("", p))
    return out


def index_images(dirs: list[Path]) -> dict[str, list[Path]]:
    idx: dict[str, list[Path]] = {}
    for d in dirs:
        for p in d.rglob("*"):
            if p.suffix.lower() in IMG_EXTS:
                idx.setdefault(original_stem(p.stem), []).append(p)
    return idx


def merge_exports(
    exports: list[Path], out: Path, image_dirs: list[Path] = (), own_pattern: str = OWN_PATTERN
) -> list[dict]:
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} is not empty. Use a new output folder.")
    entries: dict[str, Entry] = {}
    for exp in exports:
        for name, (text, img) in read_export(exp).items():
            if name not in entries:
                entries[name] = Entry(name, exp.name, text, img)
            else:
                e = entries[name]
                e.others.append((exp.name, text))
                if e.image is None and img is not None:
                    e.image = img
    idx = index_images(list(image_dirs))
    own = re.compile(own_pattern)
    seen: dict[str, str] = {}
    report = []
    for name in sorted(entries):
        e = entries[name]
        boxes = parse_boxes(e.text)
        disagree = [x for x, t in e.others if not same_labels(boxes, parse_boxes(t))]
        row = {
            "name": name,
            "part": "own" if own.search(name) else "public",
            "kept_from": e.export,
            "boxes": len(boxes),
            "also_in": " ".join(x for x, _ in e.others),
            "disagree_with": " ".join(disagree),
            "image": "",
            "note": "",
        }
        img = e.image
        if img is None:
            hits = idx.get(name, [])
            if len({sha1(p) for p in hits}) > 1:
                row.update(status="ambiguous_image", note=" | ".join(map(str, hits[:5])))
                report.append(row)
                continue
            img = hits[0] if hits else None
        if img is None:
            row["status"] = "missing_image"
            report.append(row)
            continue
        h = sha1(img)
        if h in seen:
            row.update(status="duplicate_image", note=f"same image as {seen[h]}")
            report.append(row)
            continue
        seen[h] = name
        dst = out / row["part"]
        (dst / "images").mkdir(parents=True, exist_ok=True)
        (dst / "labels").mkdir(parents=True, exist_ok=True)
        shutil.copy2(img, dst / "images" / f"{name}{img.suffix.lower()}")
        (dst / "labels" / f"{name}.txt").write_text(e.text, encoding="utf-8")
        row.update(status="conflict" if disagree else "ok", image=str(img))
        report.append(row)
    out.mkdir(parents=True, exist_ok=True)
    (out / "classes.txt").write_text("".join(c + "\n" for c in class_names()), encoding="utf-8")
    cats = [{"id": i, "name": n} for i, n in enumerate(class_names())]
    (out / "notes.json").write_text(json.dumps({"categories": cats}, indent=2), encoding="utf-8")
    with open(out / "merge_report.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=REPORT_COLS)
        w.writeheader()
        w.writerows(report)
    return report
