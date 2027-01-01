import csv

from mv.data.labelstudio import export_remap
from mv.data.merge import merge_exports, original_stem
from tests.test_labelstudio import FELIX, FEMI, _yolo_export


def test_original_stem():
    assert original_stem("1a2b3c4d-plastic122 - Copy") == "plastic122_-_Copy"
    assert original_stem("Metal_300") == "Metal_300"


def test_merge_priority_conflicts_missing_and_own(tmp_path):
    # Felix: has images. Femi: labels only, images in a separate folder.
    felix = _yolo_export(
        tmp_path / "felix",
        FELIX,
        {"aaaaaaaa-Metal_1": "1 0.5 0.5 0.2 0.2\n", "bbbbbbbb-IMG_20261207_1": "3 0.5 0.5 0.2 0.2\n"},
    )
    (felix / "images" / "aaaaaaaa-Metal_1.jpg").write_bytes(b"metal")
    (felix / "images" / "bbbbbbbb-IMG_20261207_1.jpg").write_bytes(b"own")
    femi = _yolo_export(tmp_path / "femi", FEMI, {})
    for p in (femi / "images").iterdir():
        p.unlink()
    (femi / "images").rmdir()
    (femi / "labels" / "cccccccc-Metal_1.txt").write_text("0 0.5 0.5 0.2 0.2\n")  # pet_bottle: disagrees
    (femi / "labels" / "dddddddd-Paper_2.txt").write_text("4 0.5 0.5 0.3 0.3\n")
    (femi / "labels" / "eeeeeeee-Paper_3.txt").write_text("4 0.5 0.5 0.3 0.3\n")
    pics = tmp_path / "pics"
    pics.mkdir()
    (pics / "Paper_2.jpg").write_bytes(b"paper")

    out = tmp_path / "out"
    report = {r["name"]: r for r in merge_exports([felix, femi], out, [pics])}
    assert report["Metal_1"]["status"] == "conflict" and report["Metal_1"]["kept_from"] == "felix"
    assert (out / "public" / "labels" / "Metal_1.txt").read_text().startswith("3 ")  # Felix 'Metal' -> metal_can
    assert report["Paper_2"]["status"] == "ok"
    assert (out / "public" / "labels" / "Paper_2.txt").read_text().startswith("4 ")
    assert report["Paper_3"]["status"] == "missing_image"
    assert report["IMG_20261207_1"]["part"] == "own"
    assert (out / "own" / "images" / "IMG_20261207_1.jpg").exists()
    assert export_remap(out) == {i: i for i in range(5)}  # notes.json/classes.txt now in canonical order
    with open(out / "merge_report.csv", encoding="utf-8") as f:
        assert len(list(csv.DictReader(f))) == 4


def test_own_pattern_matches_phone_names():
    import re

    from mv.data.merge import OWN_PATTERN

    own = re.compile(OWN_PATTERN)
    for n in ["IMG_20261207_073416813", "IMG20261205090845", "WhatsApp_Image_2026-12-07_at_08.08.13", "PXL_20261201_1"]:
        assert own.search(n), n
    for n in ["Metal_300", "plastic62", "73", "Paper_42"]:
        assert not own.search(n), n
