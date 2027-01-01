# Splits

`splits/<version>/` is written by `scripts/make_splits.py` and committed. Paths are relative to `MV_DATA`.

- `test.txt`: own photos only, used once by `scripts/final_train_test.py`.
- **v1 is frozen** (01.01.2027, approved by Femi and Felix). `test.txt` is empty; the own photos come in a v2 with the same folds.
- `fold_k/{train,val}.txt`: public data, StratifiedGroupKFold (5 folds, seed 42).
- `split_report.md`: images, groups and instances per part; leakage checks.
- `FROZEN`: present once the version is frozen (M3). Changes then go into a new version.
