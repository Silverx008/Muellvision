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
