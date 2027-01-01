# Labelling workflow

## Label names and class ids

Every Label Studio project uses `configs/labelstudio.xml` (Settings > Labeling Interface > Code): the five
snake_case names, nothing else. Label Studio numbers labels **alphabetically** on export, so its ids never match
`configs/classes.yaml`. The import scripts therefore remap by label name, using the alias table
`configs/maps/labelstudio.yaml` (it also covers the names of our first two projects, e.g. "PET Flasche",
"Pet bottle", "Plastik"). An unknown label name stops the import.

- Check an export before importing: `python scripts/remap_labelstudio.py --export <dir> --dry-run`
- Converted copy (YOLO or COCO): `python scripts/remap_labelstudio.py --export <dir> --out <new dir>` or
  `--coco result.json --out result_mv.json`
- Check any folder of YOLO labels for ids 0-4: `python scripts/check_labels.py --dir <labels dir>`

- Merge several exports into one clean folder (own photos split off into `own/`, overlaps and disagreements in
  `merge_report.csv`): `python scripts/merge_labelstudio.py --out <new dir> --export <A> --export <B> --images <dir>`

## Public export -> data store -> folds

```
python scripts/ingest_public.py --export <export dir> --exclude configs/exclude_v1.csv --review configs/label_fixes_v1.csv  # MV_DATA must be empty
python scripts/build_manifest.py && python scripts/check_labels.py
python scripts/compare_split_options.py --version v1 --leave-out configs/tetrapack_leave_out_v1.txt
python scripts/make_splits.py --version v1 --train-only tetrapack:v1_8 --leave-out configs/tetrapack_leave_out_v1.txt
```

Corrections are made in Label Studio, and the newest export counts. A table for `--review` belongs to one export only,
and the ingest refuses it for any other: `configs/label_fixes_v1.csv` fits the final export of 01.01.2027 (one stray
box), `configs/label_review_v1.csv` the export of 31.12.2026 (14:21).

Do not rename labels inside an existing project that already has annotations; the remap handles old names.

## Public folder data (RealWaste / TrashNet): review pre-labels

1. `python scripts/prelabel.py --sources realwaste trashnet` writes proposals to `<folder>/labels_auto/` and
   `MV_DATA/_prelabel_log.csv` (`needs_attention=1` = no or weak proposal, check first).
2. Import into Label Studio with pre-annotations, one project per folder:
   `pip install label-studio label-studio-converter`, then
   `label-studio-converter import yolo -i <MV_DATA>/realwaste/Plastic --image-ext .jpg -o plastic_tasks.json`
   (point the converter at a copy where `labels_auto/` is named `labels/` and `classes.txt` lists the 5 classes
   in id order), and use `configs/labelstudio.xml` as the labelling config.
3. Fix boxes and classes following `docs/labelling_rules.md`. Delete boxes on objects that are none of the 5 classes.
4. Export as **YOLO** and run `python scripts/import_reviewed.py --folder realwaste/Plastic --export <export dir>`.
5. Four-eyes rule: the partner spot-checks 10 % of each folder.

## Own photos (test set)

Label Studio, `configs/labelstudio.xml`, export YOLO per recording series, then
`python scripts/ingest_labelstudio.py --export <dir> --series YYYYMMDD_<szenario>_<licht>`.

All own photos in one export (used for the test set of 01.01.2027, `MV_own_test_export_2`):

```
python scripts/ingest_own_test.py --export <export dir> --out <dir>/muellvision_test_dataset
python scripts/build_manifest.py   # MV_DATA = training folder with the test folder's own/ copied into it
python scripts/make_splits.py --version v2 --train-only tetrapack:v1_8 --leave-out configs/tetrapack_leave_out_v1.txt
```

Recording dates are mapped to series in `configs/own_series_v2.yaml`; `configs/exclude_own_v2.csv` lists photos left out.
The folds of v2 are the same files as in v1. Keep the test folder apart from the training folder until the final run.
