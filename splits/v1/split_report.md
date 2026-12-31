# Split v1

seed 42, StratifiedGroupKFold, test = own photos only.

| part | images | groups | pet_bottle | plastic_film | beverage_carton | metal_can | paper_cardboard | sources |
|---|---|---|---|---|---|---|---|---|
| test | 0 | 0 | 0 | 0 | 0 | 0 | 0 |  |
| train only (every fold) | 92 | 1 | 0 | 0 | 145 | 0 | 0 | tetrapack 92 |
| fold 0 train | 913 | 301 | 237 | 204 | 237 | 236 | 230 | grocerystore 22, realwaste 479, taco 188, tetrapack 97, trashnet 127 |
| fold 0 val | 204 | 75 | 54 | 44 | 16 | 44 | 57 | grocerystore 6, realwaste 121, taco 30, trashnet 47 |
| fold 1 train | 912 | 300 | 223 | 206 | 231 | 209 | 231 | grocerystore 22, realwaste 481, taco 168, tetrapack 97, trashnet 144 |
| fold 1 val | 205 | 76 | 68 | 42 | 22 | 71 | 56 | grocerystore 6, realwaste 119, taco 50, trashnet 30 |
| fold 2 train | 914 | 303 | 225 | 196 | 226 | 221 | 226 | grocerystore 22, realwaste 477, taco 175, tetrapack 97, trashnet 143 |
| fold 2 val | 203 | 73 | 66 | 52 | 27 | 59 | 61 | grocerystore 6, realwaste 123, taco 43, trashnet 31 |
| fold 3 train | 913 | 302 | 242 | 196 | 233 | 216 | 225 | grocerystore 23, realwaste 481, taco 176, tetrapack 95, trashnet 138 |
| fold 3 val | 204 | 74 | 49 | 52 | 20 | 64 | 62 | grocerystore 5, realwaste 119, taco 42, tetrapack 2, trashnet 36 |
| fold 4 train | 908 | 299 | 237 | 190 | 230 | 238 | 236 | grocerystore 23, realwaste 482, taco 165, tetrapack 94, trashnet 144 |
| fold 4 val | 209 | 77 | 54 | 58 | 23 | 42 | 51 | grocerystore 5, realwaste 118, taco 53, tetrapack 3, trashnet 30 |

Leakage checks passed: no group or identical image in train and val of a fold,
no test image in any fold, every public image in exactly one val fold (train-only images in none).
