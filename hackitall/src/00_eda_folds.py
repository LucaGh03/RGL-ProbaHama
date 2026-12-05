"""Pasul 0 (rulează O SINGURĂ DATĂ Omul 1): EDA rapid, verificare duplicate și generare data/folds.csv."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils import CLASS_NAMES, PROJECT_ROOT, find_data_dir, load_npz_data, seed_everything


def compute_md5(images: np.ndarray) -> list[str]:
    """Calculează hash-ul MD5 exact pentru fiecare imagine din array."""
    return [hashlib.md5(img.tobytes()).hexdigest() for img in images]


def main() -> None:
    seed_everything(42)
    data_dir = find_data_dir()
    print(f"Am găsit datele în: {data_dir}")

    X_train, y_train, train_ids, X_test, test_ids = load_npz_data(data_dir)
    print(f"X_train: {X_train.shape}, dtype={X_train.dtype}, min={X_train.min()}, max={X_train.max()}")
    print(f"X_test:  {X_test.shape}, dtype={X_test.dtype}, min={X_test.min()}, max={X_test.max()}")

    print("\nDistribuția claselor în Train:")
    counts = pd.Series(y_train).value_counts().sort_index()
    for cls_idx in range(8):
        cnt = int(counts.get(cls_idx, 0))
        pct = 100.0 * cnt / len(y_train)
        print(f"  [{cls_idx}] {CLASS_NAMES[cls_idx]:<22s}: {cnt:5d} ({pct:5.2f}%)")

    # Verificare duplicate exacte în train și overlap train-test
    train_hashes = compute_md5(X_train)
    test_hashes = compute_md5(X_test)

    unique_train = len(set(train_hashes))
    dup_in_train = len(train_hashes) - unique_train
    overlap_train_test = len(set(train_hashes).intersection(set(test_hashes)))

    print(f"\nDuplicate exacte în train: {dup_in_train} imagini")
    print(f"Imagini identice între train și test: {overlap_train_test}")

    df = pd.DataFrame(
        {
            "idx": np.arange(len(X_train)),
            "id": train_ids,
            "label": y_train,
            "md5": train_hashes,
        }
    )

    if dup_in_train > 0:
        conflict_counts = df.groupby("md5")["label"].nunique()
        n_conflicts = int((conflict_counts > 1).sum())
        print(f"Atenție: hash-uri duplicate cu etichete diferite: {n_conflicts}")
        print("Folosim StratifiedGroupKFold (grupare după md5) pentru ZERO data leakage.")
        splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
        folds = np.zeros(len(df), dtype=np.int64)
        for fold, (_, val_idx) in enumerate(splitter.split(df, df["label"], groups=df["md5"])):
            folds[val_idx] = fold
    else:
        print("Zero duplicate în train -> folosim StratifiedKFold(n_splits=5, random_state=42).")
        splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        folds = np.zeros(len(df), dtype=np.int64)
        for fold, (_, val_idx) in enumerate(splitter.split(df, df["label"])):
            folds[val_idx] = fold

    df["fold"] = folds
    df = df[["idx", "id", "label", "fold", "md5"]]

    out_path = PROJECT_ROOT / "data" / "folds.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)

    print("\nDistribuția pe fold-uri (număr imagini per fold x clasă):")
    print(pd.crosstab(df["fold"], df["label"]))
    print(f"\n[OK] Am salvat: {out_path}")
    print("IMPORTANT: Urcă 'data/folds.csv' pe GitHub acum ca toată echipa să folosească exact aceleași fold-uri!")


if __name__ == "__main__":
    main()
