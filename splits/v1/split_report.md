# Split v1

seed 42, StratifiedGroupKFold, test = own photos only.

| part | images | groups | pet_bottle | plastic_film | beverage_carton | metal_can | paper_cardboard | sources |
|---|---|---|---|---|---|---|---|---|
| test | 0 | 0 | 0 | 0 | 0 | 0 | 0 |  |
| train only (every fold) | 92 | 1 | 0 | 0 | 145 | 0 | 0 | tetrapack 92 |
| fold 0 train | 912 | 299 | 237 | 203 | 233 | 134 | 230 | grocerystore 22, realwaste 480, taco 188, tetrapack 94, trashnet 128 |
| fold 0 val | 205 | 77 | 54 | 45 | 20 | 22 | 57 | grocerystore 6, realwaste 120, taco 30, tetrapack 3, trashnet 46 |
| fold 1 train | 910 | 301 | 225 | 207 | 235 | 121 | 230 | grocerystore 23, realwaste 481, taco 164, tetrapack 97, trashnet 145 |
| fold 1 val | 207 | 75 | 66 | 41 | 18 | 35 | 57 | grocerystore 5, realwaste 119, taco 54, trashnet 29 |
| fold 2 train | 914 | 303 | 227 | 196 | 223 | 120 | 226 | grocerystore 22, realwaste 481, taco 175, tetrapack 95, trashnet 141 |
| fold 2 val | 203 | 73 | 64 | 52 | 30 | 36 | 61 | grocerystore 6, realwaste 119, taco 43, tetrapack 2, trashnet 33 |
| fold 3 train | 909 | 299 | 236 | 192 | 233 | 115 | 227 | grocerystore 23, realwaste 481, taco 169, tetrapack 97, trashnet 139 |
| fold 3 val | 208 | 77 | 55 | 56 | 20 | 41 | 60 | grocerystore 5, realwaste 119, taco 49, trashnet 35 |
| fold 4 train | 915 | 303 | 239 | 194 | 233 | 134 | 235 | grocerystore 22, realwaste 477, taco 176, tetrapack 97, trashnet 143 |
| fold 4 val | 202 | 73 | 52 | 54 | 20 | 22 | 52 | grocerystore 6, realwaste 123, taco 42, trashnet 31 |

Leakage checks passed: no group or identical image in train and val of a fold,
no test image in any fold, every public image in exactly one val fold (train-only images in none).
