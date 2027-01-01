# Split v2

seed 42, StratifiedGroupKFold, test = own photos only.

| part | images | groups | pet_bottle | plastic_film | beverage_carton | metal_can | paper_cardboard | sources |
|---|---|---|---|---|---|---|---|---|
| test | 170 | 4 | 82 | 127 | 65 | 72 | 68 | own 170 |
| train only (every fold) | 55 | 1 | 0 | 0 | 76 | 0 | 0 | tetrapack 55 |
| fold 0 train | 918 | 351 | 210 | 196 | 259 | 213 | 228 | bower 46, grocerystore 23, realwaste 485, reclaim 13, taco 162, tetrapack 60, trashnet 129 |
| fold 0 val | 224 | 90 | 61 | 47 | 28 | 63 | 53 | bower 11, grocerystore 5, realwaste 120, taco 43, trashnet 45 |
| fold 1 train | 922 | 352 | 205 | 200 | 257 | 205 | 223 | bower 46, grocerystore 23, realwaste 485, reclaim 13, taco 151, tetrapack 60, trashnet 144 |
| fold 1 val | 220 | 89 | 66 | 43 | 30 | 71 | 58 | bower 11, grocerystore 5, realwaste 120, taco 54, trashnet 30 |
| fold 2 train | 932 | 355 | 229 | 190 | 246 | 232 | 228 | bower 45, grocerystore 22, realwaste 480, reclaim 13, taco 172, tetrapack 57, trashnet 143 |
| fold 2 val | 210 | 86 | 42 | 53 | 41 | 44 | 53 | bower 12, grocerystore 6, realwaste 125, taco 33, tetrapack 3, trashnet 31 |
| fold 3 train | 928 | 354 | 222 | 197 | 253 | 236 | 222 | bower 45, grocerystore 22, realwaste 485, reclaim 13, taco 169, tetrapack 58, trashnet 136 |
| fold 3 val | 214 | 87 | 49 | 46 | 34 | 40 | 59 | bower 12, grocerystore 6, realwaste 120, taco 36, tetrapack 2, trashnet 38 |
| fold 4 train | 923 | 353 | 218 | 189 | 209 | 218 | 223 | bower 46, grocerystore 22, realwaste 485, taco 166, tetrapack 60, trashnet 144 |
| fold 4 val | 219 | 88 | 53 | 54 | 78 | 58 | 58 | bower 11, grocerystore 6, realwaste 120, reclaim 13, taco 39, trashnet 30 |

Leakage checks passed: no group or identical image in train and val of a fold,
no test image in any fold, every public image in exactly one val fold (train-only images in none).
