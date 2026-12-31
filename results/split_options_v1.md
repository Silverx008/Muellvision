# Split options v1 (seed 42)

All public boxes: pet_bottle 291, plastic_film 248, beverage_carton 253, metal_can 156, paper_cardboard 287

Validation boxes per fold, smallest to largest fold (sum over the five folds).

| option | val images | pet_bottle | plastic_film | beverage_carton | metal_can | paper_cardboard | train-only images |
|---|---|---|---|---|---|---|---|
| A: TACO in the folds, TetraPack block train-only | 205 per fold | 52-66 (291) | 41-56 (248) | 18-30 (108) | 22-41 (156) | 52-61 (287) | 92 |
| B: everything in the folds | 223 per fold | 37-70 (291) | 41-56 (248) | 19-160 (253) | 21-41 (156) | 52-61 (287) | 0 |
| C: TACO train-only | 180 per fold | 15-32 (103) | 35-37 (179) | 12-157 (215) | 18-19 (91) | 37-39 (192) | 218 |
| D: TACO and TetraPack block train-only | 161 per fold | 16-31 (103) | 35-37 (179) | 11-16 (70) | 18-19 (91) | 37-39 (192) | 310 |
