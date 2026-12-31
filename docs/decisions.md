# Decision log

| Date | Decision | Why |
|---|---|---|
| 18.11.2026 | 5 trained classes (pet_bottle, plastic_film, beverage_carton, metal_can, paper_cardboard); Sortierrest is a confidence rule with threshold τ | Residual is open-ended and cannot be learned as one class; τ is tuned in the CV |
| 18.11.2026 | Ultralytics as pinned pip dependency (8.4.200), no fork | Reproducible, less to maintain. AGPL-3.0: repo stays private |
| 19.11.2026 | Own photos = test set only; training and grouped 5-fold CV on public data | Femi's decision. The test result then also measures transfer to our own setup (Doku topic) |
| 19.11.2026 | Local `Muelvision_Dataset` = RealWaste + TrashNet (identified by file names and image sizes). It has no boxes, so boxes are proposed with YOLO-World and reviewed in Label Studio | Classification data cannot train a detector without boxes |
| 19.11.2026 | Groups: TACO per photo batch, RealWaste/TrashNet per image, own photos per recording series | TACO batches are photo sessions with similar scenes; per-batch grouping is the stricter leakage guard. The other two sets have no session info |
| 19.11.2026 | Folds stratified by source dataset + dominant class | Every fold gets a similar dataset and class mix |
| 19.11.2026 | Training on Colab (T4) or the lab PC (RTX 4090); laptop (i5-1035G1, no GPU) only for data prep and smoke tests | No GPU on the laptop |
| 19.11.2026 | Split lists store paths relative to `MV_DATA`; absolute lists are generated at train time (`mv.splits.materialize`) | Same committed split works on Colab, lab PC and laptop |
| 19.11.2026 | Manifest at `manifests/manifest.csv` (not `data/`) | `data/` is git-ignored as a whole |
| 14.12.2026 | TACO can be downloaded/converted for selected classes only (`--classes`); labels still use the full 5-class map in `configs/maps/taco.yaml`. All map names checked against TACO `annotations.json` (60 categories) | Saves download time and Drive space (~470 of 1500 images for pet_bottle, beverage_carton, paper_cardboard). Labelling all mapped classes keeps cans and film in those images from becoming false background |
| 14.12.2026 | TACO licence: annotations CC BY 4.0 (Proença & Simões 2020), images from Flickr under their own terms; used in CV folds only, cited in the Doku | Licence check before use, per project rules |
| 29.12.2026 | 97 images from TetraPack Data v1 (EcosiftGowri, Roboflow Universe, CC BY 4.0) are used as public training data for `beverage_carton`; cited in the Doku with licence and changes (own labels, subset) | Femi's decision. They hold 151 of the 169 public carton boxes. Licence checked on the dataset page. Open: group unit for the folds, because several photos show the same pack and background |
| 31.12.2026 | 28 images (20 carton products on sale in Swedish shops) from the Grocery Store Dataset (Klasson et al., WACV 2019, commit `fc80ba9`) prepared as extra public data for `beverage_carton`; CV folds only, never test. Femi confirms by importing them into Label Studio. Proposed fold group: product name | Femi asked for another carton source: TetraPack Data has only near-duplicates left. Licence: MIT (`LICENSE` in the dataset's GitHub repo, checked 31.12.2026); keep the licence text with the images and cite the paper in the Doku. Limits: 348 px wide, packs held in a hand in shops, unopened, some blurred cartons in the background |
