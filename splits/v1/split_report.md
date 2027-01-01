# Split v1

seed 42, StratifiedGroupKFold, test = own photos only.

| part | images | groups | pet_bottle | plastic_film | beverage_carton | metal_can | paper_cardboard | sources |
|---|---|---|---|---|---|---|---|---|
| test | 0 | 0 | 0 | 0 | 0 | 0 | 0 |  |
| train only (every fold) | 55 | 1 | 0 | 0 | 76 | 0 | 0 | tetrapack 55 |
| fold 0 train | 919 | 347 | 218 | 186 | 248 | 235 | 230 | bower 46, grocerystore 23, realwaste 478, reclaim 13, taco 175, tetrapack 58, trashnet 126 |
| fold 0 val | 219 | 86 | 66 | 58 | 42 | 41 | 55 | bower 11, grocerystore 5, realwaste 118, taco 35, tetrapack 2, trashnet 48 |
| fold 1 train | 920 | 346 | 219 | 203 | 259 | 204 | 228 | bower 46, grocerystore 22, realwaste 478, reclaim 13, taco 156, tetrapack 60, trashnet 145 |
| fold 1 val | 218 | 87 | 65 | 41 | 31 | 72 | 57 | bower 11, grocerystore 6, realwaste 118, taco 54, trashnet 29 |
| fold 2 train | 925 | 347 | 238 | 194 | 256 | 232 | 226 | bower 45, grocerystore 22, realwaste 472, reclaim 13, taco 173, tetrapack 57, trashnet 143 |
| fold 2 val | 213 | 86 | 46 | 50 | 34 | 44 | 59 | bower 12, grocerystore 6, realwaste 124, taco 37, tetrapack 3, trashnet 31 |
| fold 3 train | 923 | 347 | 223 | 193 | 260 | 218 | 224 | bower 45, grocerystore 22, realwaste 476, reclaim 13, taco 169, tetrapack 60, trashnet 138 |
| fold 3 val | 215 | 86 | 61 | 51 | 30 | 58 | 61 | bower 12, grocerystore 6, realwaste 120, taco 41, trashnet 36 |
| fold 4 train | 920 | 346 | 238 | 200 | 213 | 215 | 232 | bower 46, grocerystore 23, realwaste 480, taco 167, tetrapack 60, trashnet 144 |
| fold 4 val | 218 | 87 | 46 | 44 | 77 | 61 | 53 | bower 11, grocerystore 5, realwaste 116, reclaim 13, taco 43, trashnet 30 |

Leakage checks passed: no group or identical image in train and val of a fold,
no test image in any fold, every public image in exactly one val fold (train-only images in none).
