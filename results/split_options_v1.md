# Split options v1 (seed 42)

All public boxes: pet_bottle 284, plastic_film 244, beverage_carton 359, metal_can 276, paper_cardboard 285

Validation boxes per fold, smallest to largest fold (sum over the five folds).

| option | val images | pet_bottle | plastic_film | beverage_carton | metal_can | paper_cardboard | train-only images |
|---|---|---|---|---|---|---|---|
| A: TACO in the folds, TetraPack block train-only | 217 per fold | 46-66 (284) | 41-58 (244) | 30-77 (214) | 41-72 (276) | 53-61 (285) | 92 |
| B: everything in the folds | 235 per fold | 45-71 (284) | 41-58 (244) | 29-184 (359) | 42-73 (276) | 53-60 (285) | 0 |
| C: TACO train-only | 193 per fold | 15-32 (103) | 35-39 (180) | 22-168 (322) | 37-40 (196) | 37-39 (192) | 210 |
| D: TACO and TetraPack block train-only | 175 per fold | 16-31 (103) | 35-37 (180) | 23-75 (177) | 37-41 (196) | 37-39 (192) | 302 |
