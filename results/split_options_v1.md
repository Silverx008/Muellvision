# Split options v1 (seed 42)

All public boxes: pet_bottle 271, plastic_film 243, beverage_carton 287, metal_can 276, paper_cardboard 281

Validation boxes per fold, smallest to largest fold (sum over the five folds).

| option | val images | pet_bottle | plastic_film | beverage_carton | metal_can | paper_cardboard | train-only images |
|---|---|---|---|---|---|---|---|
| A: TACO in the folds, TetraPack block train-only | 217 per fold | 42-66 (271) | 43-54 (243) | 28-78 (211) | 40-71 (276) | 53-59 (281) | 55 |
| B: everything in the folds | 228 per fold | 39-67 (271) | 43-53 (243) | 31-112 (287) | 40-71 (276) | 51-59 (281) | 0 |
| C: TACO train-only | 187 per fold | 15-32 (103) | 37-38 (188) | 23-99 (253) | 38-40 (196) | 37-39 (192) | 205 |
| D: TACO and TetraPack block train-only | 176 per fold | 16-31 (103) | 37-39 (188) | 23-73 (177) | 37-41 (196) | 37-39 (192) | 260 |
