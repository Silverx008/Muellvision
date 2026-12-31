# Split options v1 (seed 42)

All public boxes: pet_bottle 291, plastic_film 248, beverage_carton 253, metal_can 280, paper_cardboard 287

Validation boxes per fold, smallest to largest fold (sum over the five folds).

| option | val images | pet_bottle | plastic_film | beverage_carton | metal_can | paper_cardboard | train-only images |
|---|---|---|---|---|---|---|---|
| A: TACO in the folds, TetraPack block train-only | 205 per fold | 49-68 (291) | 42-58 (248) | 16-27 (108) | 42-71 (280) | 51-62 (287) | 92 |
| B: everything in the folds | 223 per fold | 37-80 (291) | 42-56 (248) | 20-160 (253) | 43-71 (280) | 53-62 (287) | 0 |
| C: TACO train-only | 180 per fold | 15-32 (103) | 35-37 (179) | 13-158 (215) | 38-40 (196) | 37-39 (192) | 218 |
| D: TACO and TetraPack block train-only | 161 per fold | 16-31 (103) | 35-37 (179) | 13-15 (70) | 37-40 (196) | 37-39 (192) | 310 |
