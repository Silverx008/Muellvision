"""Ingest the Label Studio project MV_public_train (YOLO export with images) into the data store.

The export mixes several public datasets in one folder. Every image is sorted back into
``<source>/<series>/images|labels`` by its file name, class ids are remapped by label name, exact duplicate images
are kept once, and images larger than ``max_side`` are downscaled (EXIF rotation applied first, because Label Studio
draws boxes on the rotated image). The export itself is only read.

Optional: an exclude list (``configs/exclude_v1.csv``) leaves out images with label problems. A row that gives the
full export name ('hash-name') drops only that copy of an image that was imported twice. A label review table
(``configs/label_review_v1.csv``) applies its rows with action ``remove`` or ``relabel`` to the copied labels; a row
names the box by image, class and position, so nothing is changed by accident.
"""

from __future__ import annotations

import csv
import hashlib
import re
import shutil
from collections import Counter
from pathlib import Path

from mv.config import class_id
from mv.data.labelstudio import export_remap, remap_yolo_text
from mv.data.merge import parse_boxes
from mv.data.yolo import IMG_EXTS, Box, sha1, write_labels

PREFIX = re.compile(r"^[0-9a-f]{8}(?:-|__)")  # uploaded files: 'hash-name', local storage: 'hash__name'
RULES = [  # file name pattern -> (source, series); the series is the first group unless given
    (re.compile(r"^(batch_\d+)_"), "taco", None),
    (re.compile(r"^gsd_(?:train|test)_"), "grocerystore", "cartons"),
    (re.compile(r"^bower_\d+$"), "bower", "cartons"),
    (re.compile(r"^reclaim_\d+$"), "reclaim", "belt"),
    (re.compile(r"^\d+$"), "tetrapack", "v1"),
    (re.compile(r"^([A-Z][A-Za-z_]+?)_\d+(?:_-_Copy)?$"), "realwaste", None),
    (re.compile(r"^([a-z]+)\d+(?:_-_Copy)?$"), "trashnet", None),
]


def original_name(stem: str) -> str:
    return PREFIX.sub("", stem)


def classify(name: str) -> tuple[str, str]:
    """Original image name -> (source, series). Unknown names stop the ingest (they could be own photos)."""
    for pattern, source, series in RULES:
        m = pattern.match(name)
        if m:
            return source, series or m.group(1)
    raise ValueError(f"{name}: file name fits no public source; own photos do not belong into this export")


def read_review(path: Path) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            out.setdefault(r["image"], []).append(r)
    return out


def labels_digest(export: Path) -> str:
    """Fingerprint of all label files, to tie a review table to the one export it was made for."""
    h = hashlib.sha1()
    for f in sorted((export / "labels").glob("*.txt")):
        h.update(f.name.encode() + b"\n" + f.read_bytes().replace(b"\r\n", b"\n") + b"\n")
    return h.hexdigest()


def check_review_fits(review: Path, export: Path) -> None:
    """A newer export holds the labellers' own decisions; an older review table must never overrule them."""
    stamp = review.with_suffix(".sha1")
    if not stamp.exists() or stamp.read_text().strip() != labels_digest(export):
        raise ValueError(f"{review.name} was made for another export. Ingest this export without --review.")


def apply_review(boxes: list[Box], rows: list[dict], image: str = "") -> list[Box]:
    """Apply 'remove' and 'relabel' rows. Every such row must match exactly one box."""
    boxes = list(boxes)
    for r in rows:
        if r["action"] not in ("remove", "relabel"):
            continue
        pos = [float(r[k]) for k in ("xc", "yc", "w", "h")]
        cls = class_id(r["class"])
        hits = [b for b in boxes if b.cls == cls
                and max(abs(p - q) for p, q in zip(pos, (b.xc, b.yc, b.w, b.h))) < 1e-3]
        if len(hits) != 1:
            raise ValueError(f"{image}: review row for {r['class']} at {pos} matches {len(hits)} boxes; "
                             "the labels changed after the review, so review this image again")
        i = boxes.index(hits[0])
        if r["action"] == "remove":
            del boxes[i]
        else:
            b = boxes[i]
            boxes[i] = Box(class_id(r["new_class"]), b.xc, b.yc, b.w, b.h)
    return boxes


def copy_image(src: Path, dst: Path, max_side: int) -> None:
    from PIL import Image, ImageOps

    with Image.open(src) as im:
        if max(im.size) <= max_side and im.getexif().get(274, 1) == 1:
            shutil.copy2(src, dst)
            return
        im = ImageOps.exif_transpose(im).convert("RGB")
        im.thumbnail((max_side, max_side), Image.LANCZOS)
        im.save(dst, quality=92)


def read_exclude(path: Path) -> set[str]:
    with open(path, newline="", encoding="utf-8") as f:
        return {r["image"] for r in csv.DictReader(f)}


def ingest_public(
    export: Path, dst_root: Path, review: Path | None = None, max_side: int = 1280, exclude: Path | None = None
) -> Counter:
    remap = export_remap(export)
    if review:
        check_review_fits(review, export)
    fixes = read_review(review) if review else {}
    stats: Counter = Counter()
    seen: dict[str, str] = {}
    imgs = sorted((p for p in (export / "images").iterdir() if p.suffix.lower() in IMG_EXTS),
                  key=lambda p: (original_name(p.stem), p.name))
    names = {original_name(p.stem) for p in imgs}
    if set(fixes) - names:
        raise ValueError(f"review names images that are not in the export: {sorted(set(fixes) - names)[:5]}")
    skip = read_exclude(exclude) if exclude else set()
    copies = {n for n in skip if PREFIX.match(n)}  # a copy that is gone from a later export needs no action
    missing = sorted(skip - copies - names)
    if missing:
        raise ValueError(f"exclude list names images that are not in the export: {missing[:5]}")
    lost = {original_name(n) for n in copies} - {original_name(p.stem) for p in imgs if p.stem not in copies} - skip
    if lost & names:
        raise ValueError(f"exclude list would drop every copy of: {sorted(lost & names)[:5]}")
    for img in imgs:
        name = original_name(img.stem)
        if name in skip:
            stats["images excluded by list"] += 1
            continue
        if img.stem in copies:
            stats["second copies dropped by list"] += 1
            continue
        source, series = classify(name)
        h = sha1(img)
        if h in seen:
            stats["exact duplicates skipped"] += 1
            continue
        seen[h] = name
        out = dst_root / source / series
        dst = out / "images" / f"{name}.jpg"
        if dst.exists():
            raise FileExistsError(f"{dst} exists. Use an empty data store for a new dataset version.")
        dst.parent.mkdir(parents=True, exist_ok=True)
        lbl = export / "labels" / f"{img.stem}.txt"
        boxes = parse_boxes(remap_yolo_text(lbl.read_text(), remap, str(lbl)) if lbl.exists() else "")
        fixed = apply_review(boxes, fixes.get(name, []), name)
        copy_image(img, dst, max_side)
        write_labels(out / "labels" / f"{name}.txt", fixed)
        stats[f"{source} images"] += 1
        stats["boxes removed by review"] += len(boxes) - len(fixed)
    return stats
