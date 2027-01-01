import json

import pytest

from mv.data.checks import check_label_dir
from mv.data.labelstudio import build_remap, export_remap, ingest_series, normalise, remap_coco, remap_yolo_text

# Category lists of the two real Label Studio exports (alphabetical ids), 14.12.2026
FEMI = {0: "Getränkekarton", 1: "Kunststofffolie", 2: "Metalldose", 3: "PET Flasche", 4: "Papier und Pappe"}
FELIX = {0: "Getränkekarton", 1: "Metal", 2: "Paper+Cardboard", 3: "Pet bottle", 4: "Plastik"}


def test_normalise():
    assert normalise(" Paper+Cardboard ") == "paper_cardboard"
    assert normalise("PET Flasche") == "pet_flasche"


@pytest.mark.parametrize(
    "names, expected",
    [
        (FEMI, {0: 2, 1: 1, 2: 3, 3: 0, 4: 4}),
        (FELIX, {0: 2, 1: 3, 2: 4, 3: 0, 4: 1}),
        # canonical names, as Label Studio exports configs/labelstudio.xml (alphabetical)
        (
            dict(enumerate(["beverage_carton", "metal_can", "paper_cardboard", "pet_bottle", "plastic_film"])),
            {0: 2, 1: 3, 2: 4, 3: 0, 4: 1},
        ),
    ],
)
def test_both_exports_map_by_name(names, expected):
    assert build_remap(names) == expected


def test_unknown_label_fails_loudly():
    with pytest.raises(ValueError, match="Glas"):
        build_remap({0: "Pet bottle", 1: "Glas"})


def test_remap_yolo_text_rejects_undefined_id():
    assert remap_yolo_text("3 0.5 0.5 0.2 0.2\n\n", {3: 0}) == "0 0.5 0.5 0.2 0.2\n"
    with pytest.raises(ValueError, match="class id 7"):
        remap_yolo_text("7 0.5 0.5 0.2 0.2", {3: 0})


def test_remap_coco():
    coco = {
        "categories": [{"id": i, "name": n} for i, n in FELIX.items()],
        "annotations": [{"id": 1, "category_id": 4, "bbox": [0, 0, 5, 5]}, {"id": 2, "category_id": 0, "bbox": []}],
    }
    out = remap_coco(coco)
    assert [a["category_id"] for a in out["annotations"]] == [1, 2]
    assert out["categories"][0] == {"id": 0, "name": "pet_bottle"}
    assert coco["annotations"][0]["category_id"] == 4  # input untouched


def _yolo_export(root, names, labels, use_notes=False):
    (root / "images").mkdir(parents=True)
    (root / "labels").mkdir()
    if use_notes:
        cats = [{"id": i, "name": n} for i, n in names.items()]
        (root / "notes.json").write_text(json.dumps({"categories": cats}), encoding="utf-8")
    else:
        (root / "classes.txt").write_text("\n".join(names[i] for i in sorted(names)), encoding="utf-8")
    for stem, text in labels.items():
        (root / "images" / f"{stem}.jpg").write_bytes(b"x")
        if text is not None:
            (root / "labels" / f"{stem}.txt").write_text(text)
    return root


@pytest.mark.parametrize("use_notes", [False, True])
def test_export_remap_reads_classes_or_notes(tmp_path, use_notes):
    exp = _yolo_export(tmp_path / "exp", FELIX, {}, use_notes)
    assert export_remap(exp)[4] == 1


def test_ingest_series_remaps_and_keeps_background(tmp_path):
    exp = _yolo_export(tmp_path / "exp", FEMI, {"a": "3 0.5 0.5 0.2 0.2\n0 0.4 0.4 0.1 0.1\n", "b": None})
    assert ingest_series(exp, "20261214_stand_led", tmp_path / "data") == 2
    lbl = tmp_path / "data" / "own" / "20261214_stand_led" / "labels"
    assert (lbl / "20261214_stand_led_0001.txt").read_text().split("\n")[:2] == [
        "0 0.5 0.5 0.2 0.2",
        "2 0.4 0.4 0.1 0.1",
    ]
    assert (lbl / "20261214_stand_led_0002.txt").read_text() == ""
    assert check_label_dir(lbl) == (2, [])


def test_check_label_dir_flags_ids_outside_range(tmp_path):
    (tmp_path / "classes.txt").write_text("a\nb\n")
    (tmp_path / "x.txt").write_text("5 0.5 0.5 0.2 0.2\n")
    n, errors = check_label_dir(tmp_path)
    assert n == 1 and "class id 5" in errors[0]


def test_ingest_own_sorts_by_date_and_drops_exif(tmp_path):
    from PIL import Image

    from mv.data.labelstudio import ingest_own

    names = ["0a1b2c3d__IMG20261205090000", "0a1b2c3e-20261229_160000", "0a1b2c3f-20261229_170000"]
    exp = _yolo_export(tmp_path / "exp", FEMI, {n: "3 0.5 0.5 0.2 0.2\n" for n in names})
    exif = Image.Exif()
    exif[274] = 6  # stored rotated
    exif.get_ifd(0x8825)[1] = "N"
    for n in names:
        Image.new("RGB", (2000, 1000)).save(exp / "images" / f"{n}.jpg", exif=exif)
    days = {"20261205": "20261205_matte_led", "20261229": "20261229_matte_led"}
    out = tmp_path / "data"
    assert ingest_own(exp, out, days, {"20261229_170000"}) == {"20261205_matte_led": 1, "20261229_matte_led": 1}
    with Image.open(out / "own/20261205_matte_led/images/IMG20261205090000.jpg") as im:
        assert im.size == (640, 1280) and not im.getexif()
    assert (out / "own/20261229_matte_led/labels/20261229_160000.txt").read_text().startswith("0 0.5")
    with pytest.raises(FileExistsError):
        ingest_own(exp, out, days)
    with pytest.raises(ValueError, match="no recording series"):
        ingest_own(exp, tmp_path / "other", {"20261205": "x"})
    with pytest.raises(ValueError, match="not in the export"):
        ingest_own(exp, tmp_path / "other2", days, {"nope"})
