# Data sources and licences

Verify each licence before the Doku and cite the datasets there.

| Source | What | Licence (to verify) | Role | Group unit |
|---|---|---|---|---|
| RealWaste (UCI, Single et al. 2023) | 524x524 photos, folder per material class, no boxes | CC BY 4.0 | CV folds | same object or product (`configs/object_groups_v1.yaml`) |
| TrashNet (Yang & Thung 2016) | 512x384 photos on white background, folder per class, no boxes | MIT (repo) | CV folds | same object or product (`configs/object_groups_v1.yaml`) |
| TACO (Proença & Simões 2020) | litter in the wild, COCO boxes, 60 categories | annotations CC BY 4.0; images from Flickr, check terms | CV folds | photo batch |
| Bower waste annotations (Bower / Sugi Group AB with Google.org), <https://huggingface.co/datasets/BowerApp/bower-waste-annotations> | phone photos of household waste with boxes; we prepared 58 images, one carton each | MIT (dataset card, checked 31.12.2026) | CV folds | image |
| RECLAIM Tetra Pak waste (FORTH & IRIS Technology Solutions 2024), <https://doi.org/10.5281/zenodo.11504685> | crushed cartons on a dark conveyor belt from above, no boxes; we prepared 13 RGB images with 50 own boxes | CC BY 4.0 (Zenodo page, checked 31.12.2026) | CV folds | all images one group |
| Grocery Store Dataset (Klasson, Zhang & Kjellström, WACV 2019), <https://github.com/marcusklasson/GroceryStoreDataset> | smartphone photos in shops, 81 classes, no boxes; we prepared 28 images of 20 carton products with our own boxes | MIT (repo, checked 31.12.2026) | CV folds | product name |
| TetraPack Data v1 (EcosiftGowri, Roboflow Universe, 21.03.2024), <https://universe.roboflow.com/ecosiftgowri/tetrapack-data/dataset/1> | beverage cartons, 156 images stretched to 640x640, with boxes; we use 97 (`1.jpg` to `100.jpg`) with our own labels | CC BY 4.0 (checked on the dataset page 29.12.2026) | CV folds; photos 8-100 training only | photos 8-100 one group, because they show the same packs and background |
| Own photos | top-down camera on dark mat, recording series | own | test set only | series |

## Local folder `Muelvision_Dataset` (inspected 19.11.2026)

| Folder | Images | RealWaste (524x524) | TrashNet (512x384) | Maps to |
|---|---|---|---|---|
| Cardboard | 461 | 461 | 0 | paper_cardboard |
| Paper | 1094 | 500 | 594 | paper_cardboard |
| Metal | 1200 | 790 | 410 | metal_can (incl. foil and other metal objects) |
| Plastic | 1403 | 921 | 482 | pet_bottle or plastic_film (decided per image in review) |
| Miscellaneous Trash | 495 | 495 | 0 | negative / background (box any trained class seen) |

No folder is dedicated to beverage cartons (a few are in `Cardboard`). They come from TetraPack Data, the
Grocery Store Dataset, Bower, RECLAIM and TACO (`Drink carton`).
