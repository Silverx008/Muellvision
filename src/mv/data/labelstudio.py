"""Label Studio exports: remap labels to configs/classes.yaml by name, and ingest own recording series.

Label Studio numbers labels alphabetically in its YOLO and COCO exports (beverage_carton = 0, ...), and older
projects use other label names. So an export is never taken by its ids: every export id is looked up by its
name in configs/maps/labelstudio.yaml and rewritten to the canonical id.
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

from mv.config import class_id, class_names, load_yaml
from mv.data.yolo import IMG_EXTS
from mv.paths import CONFIGS

MAP_FILE = CONFIGS / "maps" / "labelstudio.yaml"


def normalise(name: str) -> str:
    return re.sub(r"[\s\-+/_]+", "_", name.strip().lower()).strip("_")


def alias_map(map_file: Path = MAP_FILE) -> dict[str, str]:
    """Normalised label name -> canonical class name (canonical names always map to themselves)."""
    aliases = {normalise(c): c for c in class_names()}
    for k, v in (load_yaml(map_file).get("map") or {}).items():
        if v not in class_names():
            raise ValueError(f"{map_file}: '{k}' maps to unknown class '{v}'")
        aliases[normalise(k)] = v
    return aliases


def build_remap(names: dict[int, str], map_file: Path = MAP_FILE) -> dict[int, int]:
    """Export id -> canonical id. Raises on names that are not in the alias table."""
    aliases = alias_map(map_file)
    unknown = sorted(n for n in names.values() if normalise(n) not in aliases)
    if unknown:
        raise ValueError(f"unknown Label Studio label(s) {unknown}. Add them to {map_file} after checking them.")
    return {i: class_id(aliases[normalise(n)]) for i, n in names.items()}


def export_names(export: Path) -> dict[int, str]:
    """Label names by export id, from classes.txt (YOLO export) or notes.json (written next to it)."""
    classes_txt = export / "classes.txt"
    if classes_txt.exists():
        lines = [ln.strip() for ln in classes_txt.read_text(encoding="utf-8").splitlines() if ln.strip()]
        return dict(enumerate(lines))
    notes = export / "notes.json"
    if notes.exists():
        return {int(c["id"]): c["name"] for c in json.loads(notes.read_text(encoding="utf-8"))["categories"]}
    raise FileNotFoundError(f"{export} has neither classes.txt nor notes.json; is this a Label Studio YOLO export?")


def export_remap(export: Path, map_file: Path = MAP_FILE) -> dict[int, int]:
    return build_remap(export_names(export), map_file)


def remap_yolo_text(text: str, remap: dict[int, int], where: str = "") -> str:
    """Rewrite the class id of every YOLO label line. Raises on an id the export does not define."""
    out = []
    for i, ln in enumerate(text.splitlines(), 1):
        if not ln.strip():
            continue
        c, *rest = ln.split()
        if int(c) not in remap:
            raise ValueError(f"{where}:{i}: class id {c} is not in the export's class list")
        out.append(" ".join([str(remap[int(c)]), *rest]))
    return "".join(ln + "\n" for ln in out)


def remap_coco(coco: dict, map_file: Path = MAP_FILE) -> dict:
    """COCO export (result.json) with categories and annotation ids rewritten to configs/classes.yaml."""
    remap = build_remap({int(c["id"]): c["name"] for c in coco["categories"]}, map_file)
    out = dict(coco)
    out["categories"] = [{"id": i, "name": n} for i, n in enumerate(class_names())]
    out["annotations"] = [{**a, "category_id": remap[int(a["category_id"])]} for a in coco.get("annotations", [])]
    return out


def ingest_series(export: Path, series: str, dst_root: Path, source: str = "own") -> int:
    remap = export_remap(export)
    imgs = sorted(p for p in (export / "images").rglob("*") if p.suffix.lower() in IMG_EXTS)
    out = dst_root / source / series
    if (out / "images").exists() and any((out / "images").iterdir()):
        raise FileExistsError(f"{out} already has images. Use a new series name.")
    for k, img in enumerate(imgs, 1):
        stem = f"{series}_{k:04d}"
        (out / "images").mkdir(parents=True, exist_ok=True)
        (out / "labels").mkdir(parents=True, exist_ok=True)
        shutil.copy2(img, out / "images" / f"{stem}{img.suffix.lower()}")
        lbl = export / "labels" / f"{img.stem}.txt"
        # Label Studio writes no file for an image without boxes: an empty file = reviewed background image
        text = remap_yolo_text(lbl.read_text(), remap, str(lbl)) if lbl.exists() else ""
        (out / "labels" / f"{stem}.txt").write_text(text)
    return len(imgs)


DATE = re.compile(r"(20\d{2})-?([01]\d)-?([0-3]\d)")


def ingest_own(
    export: Path, dst_root: Path, series_by_date: dict[str, str], exclude: set[str] = frozenset(), max_side: int = 1280
) -> dict[str, int]:
    """One export of all own photos -> ``own/<series>/``, sorted by the recording date in the file name.

    File names stay as they are (without the Label Studio prefix). Every photo is written again without EXIF, so
    no GPS position gets into the dataset. Every name in ``exclude`` must be in the export.
    """
    from PIL import Image, ImageOps

    from mv.data.merge import parse_boxes
    from mv.data.public_export import original_name
    from mv.data.yolo import write_labels

    remap = export_remap(export)
    imgs = {original_name(p.stem): p for p in sorted((export / "images").iterdir()) if p.suffix.lower() in IMG_EXTS}
    if missing := sorted(set(exclude) - set(imgs)):
        raise ValueError(f"exclude list names images that are not in the export: {missing[:5]}")
    out_root = dst_root / "own"
    if out_root.exists() and any(out_root.iterdir()):
        raise FileExistsError(f"{out_root} is not empty. Use an empty folder for a new test set.")
    counts: dict[str, int] = {}
    for name, img in sorted(imgs.items()):
        if name in exclude:
            continue
        day = DATE.search(name)
        if not day or "".join(day.groups()) not in series_by_date:
            raise ValueError(f"{name}: no recording series for this date")
        series = series_by_date["".join(day.groups())]
        lbl = export / "labels" / f"{img.stem}.txt"
        boxes = parse_boxes(remap_yolo_text(lbl.read_text(), remap, str(lbl)) if lbl.exists() else "")
        dst = out_root / series / "images" / f"{name}.jpg"
        dst.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(img) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            im.thumbnail((max_side, max_side), Image.LANCZOS)
            im.info.clear()
            im.save(dst, quality=92)
        write_labels(out_root / series / "labels" / f"{name}.txt", boxes)
        counts[series] = counts.get(series, 0) + 1
    return counts
