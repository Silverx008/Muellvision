import shutil

import pytest
from PIL import Image

from mv.data import manifest
from mv.data.public_export import apply_review, classify, ingest_public, labels_digest, original_name
from mv.data.yolo import Box, read_labels
from mv.splits import leave_out, make_splits, materialize, write_splits

HEAD = "image,class,xc,yc,w,h,action,new_class,reason\n"


@pytest.mark.parametrize("name, expected", [
    ("batch_3_IMG_4865", ("taco", "batch_3")),
    ("batch_11_000097", ("taco", "batch_11")),
    ("Miscellaneous_Trash_471", ("realwaste", "Miscellaneous_Trash")),
    ("Cardboard_312_-_Copy", ("realwaste", "Cardboard")),
    ("plastic106_-_Copy", ("trashnet", "plastic")),
    ("gsd_test_Oatly-Oat-Milk_003", ("grocerystore", "cartons")),
    ("53", ("tetrapack", "v1")),
    ("bower_1042386249325160331", ("bower", "cartons")),
    ("reclaim_1054", ("reclaim", "belt")),
])
def test_classify(name, expected):
    assert classify(name) == expected


@pytest.mark.parametrize("name", ["IMG20261205101737", "20261229_160923"])
def test_own_photo_names_are_rejected(name):
    with pytest.raises(ValueError, match="own photos"):
        classify(name)


def test_prefixes():
    assert original_name("0121d3b9__plastic393") == "plastic393"
    assert original_name("002d3f3a-paper157") == "paper157"


def test_object_groups():
    g = manifest.group_of
    assert g("realwaste", "Plastic", "Plastic_152") == g("realwaste", "Plastic", "Plastic_154")
    assert g("trashnet", "plastic", "plastic106_-_Copy") == g("trashnet", "plastic", "plastic14")
    assert g("tetrapack", "v1", "8") == g("tetrapack", "v1", "100") != g("tetrapack", "v1", "1")
    assert g("grocerystore", "cartons", "gsd_test_Alpro-Shelf-Soy-Milk_012") == g(
        "grocerystore", "cartons", "gsd_train_Alpro-Shelf-Soy-Milk_010")
    assert g("reclaim", "belt", "reclaim_1054") == g("reclaim", "belt", "reclaim_1068")
    assert g("bower", "cartons", "bower_1") != g("bower", "cartons", "bower_2")
    assert g("realwaste", "Metal", "Metal_311") == "realwaste:Metal_311"


def _export(root):
    (root / "images").mkdir(parents=True)
    (root / "labels").mkdir()
    # alphabetical Label Studio ids: metal_can = 1, pet_bottle = 3
    (root / "classes.txt").write_text("beverage_carton\nmetal_can\npaper_cardboard\npet_bottle\nplastic_film\n")
    for i, (stem, label) in enumerate([("aaaaaaaa__Metal_2", "1 0.5 0.5 0.4 0.4\n1 0.2 0.2 0.1 0.1\n"),
                                       ("bbbbbbbb-batch_1_000001", "3 0.5 0.5 0.2 0.2\n")]):
        Image.new("RGB", (64, 32), (i * 90, 10, 10)).save(root / "images" / f"{stem}.jpg")
        (root / "labels" / f"{stem}.txt").write_text(label)
    shutil.copy(root / "images" / "aaaaaaaa__Metal_2.jpg", root / "images" / "cccccccc-Metal_2_-_Copy.jpg")
    return root


def test_ingest_remaps_reviews_and_skips_duplicates(tmp_path):
    exp = _export(tmp_path / "exp")
    review = tmp_path / "review.csv"
    rows = "Metal_2,metal_can,0.2,0.2,0.1,0.1,remove,,foil\nMetal_2,metal_can,0.5,0.5,0.4,0.4,ask,,?\n"
    review.write_text(HEAD + rows)
    with pytest.raises(ValueError, match="another export"):
        ingest_public(exp, tmp_path / "data", review)
    review.with_suffix(".sha1").write_text(labels_digest(exp))
    stats = ingest_public(exp, tmp_path / "data", review)
    assert stats["exact duplicates skipped"] == 1 and stats["boxes removed by review"] == 1
    assert read_labels(tmp_path / "data/realwaste/Metal/labels/Metal_2.txt") == [Box(3, 0.5, 0.5, 0.4, 0.4)]
    assert read_labels(tmp_path / "data/taco/batch_1/labels/batch_1_000001.txt")[0].cls == 0
    with pytest.raises(FileExistsError):
        ingest_public(exp, tmp_path / "data")


def test_exclude_list(tmp_path):
    exp = _export(tmp_path / "exp")
    lst = tmp_path / "exclude.csv"
    lst.write_text("image,reason\nbatch_1_000001,test\n")
    stats = ingest_public(exp, tmp_path / "data", exclude=lst)
    assert stats["images excluded by list"] == 1 and not (tmp_path / "data/taco").exists()
    lst.write_text("image,reason\nbatch_9_000001,test\n")
    with pytest.raises(ValueError, match="not in the export"):
        ingest_public(exp, tmp_path / "data2", exclude=lst)


def test_second_copy_is_dropped_by_full_name(tmp_path):
    exp = _export(tmp_path / "exp")
    for sub, ext in (("images", "jpg"), ("labels", "txt")):
        shutil.copy(exp / sub / f"bbbbbbbb-batch_1_000001.{ext}", exp / sub / f"99999999-batch_1_000001.{ext}")
    (exp / "labels" / "99999999-batch_1_000001.txt").write_text("")
    lst = tmp_path / "exclude.csv"
    lst.write_text("image,reason\n99999999-batch_1_000001,test\n77777777-gone_1,test\n")
    stats = ingest_public(exp, tmp_path / "data", exclude=lst)
    assert stats["second copies dropped by list"] == 1
    assert (tmp_path / "data/taco/batch_1/labels/batch_1_000001.txt").read_text().strip()
    lst.write_text("image,reason\n99999999-batch_1_000001,test\nbbbbbbbb-batch_1_000001,test\n")
    with pytest.raises(ValueError, match="every copy"):
        ingest_public(exp, tmp_path / "data2", exclude=lst)


def test_rotated_image_is_stored_upright(tmp_path):
    exp = _export(tmp_path / "exp")
    exif = Image.Exif()
    exif[274] = 6
    Image.new("RGB", (64, 32)).save(exp / "images" / "bbbbbbbb-batch_1_000001.jpg", exif=exif)
    ingest_public(exp, tmp_path / "data")
    assert Image.open(tmp_path / "data/taco/batch_1/images/batch_1_000001.jpg").size == (32, 64)


def test_review_that_no_longer_fits_stops():
    row = {"class": "metal_can", "xc": "0.9", "yc": "0.9", "w": "0.1", "h": "0.1", "action": "remove", "new_class": ""}
    with pytest.raises(ValueError, match="matches 0 boxes"):
        apply_review([Box(3, 0.5, 0.5, 0.4, 0.4)], [row])


def test_train_only_sources(data_store, tmp_path, monkeypatch):
    import mv.splits as sp

    rows = manifest.scan(data_store)
    s = make_splits(rows, train_only=["taco"])
    taco = {r["path"] for r in rows if r["source"] == "taco"}
    for tr, va in s["folds"]:
        assert taco <= set(tr) and not taco & set(va)
    s["folds"][0][1].append(sorted(taco)[0])
    with pytest.raises(AssertionError):
        sp.assert_no_leakage(rows, s)
    s = make_splits(rows, train_only=["taco"])
    write_splits(s, rows, "vt", 42, out_root=tmp_path / "splits")
    monkeypatch.setattr(sp, "SPLITS", tmp_path / "splits")
    final = materialize("vt", "final", root=data_store)
    assert sum("/taco/" in ln for ln in (final.parent / "train.txt").read_text().splitlines()) == len(taco)
    with pytest.raises(ValueError, match="names no source"):
        make_splits(rows, train_only=["tacco"])


def test_leave_out(tmp_path):
    f = tmp_path / "out.txt"
    f.write_text("# note\na.jpg\n")
    assert leave_out([{"path": "a.jpg"}, {"path": "b.jpg"}], f) == [{"path": "b.jpg"}]
    with pytest.raises(ValueError, match="not in the manifest"):
        leave_out([{"path": "b.jpg"}], f)
