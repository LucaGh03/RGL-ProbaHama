import os

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

import config


def main() -> None:
    """Create deterministic 5-fold stratified CV split and save outputs/folds.csv."""
    train_path = os.path.join(config.DATA_DIR, "train.npz")
    with np.load(train_path) as data:
        ids = np.asarray(data["ids"]).reshape(-1)
        labels = np.asarray(data["labels"]).reshape(-1).astype(np.int64)

    skf = StratifiedKFold(
        n_splits=config.NUM_FOLDS,
        shuffle=True,
        random_state=config.SEED,
    )
    folds = np.empty(len(labels), dtype=np.int64)
    for fold, (_, val_idx) in enumerate(skf.split(ids, labels)):
        folds[val_idx] = fold

    df = pd.DataFrame({"id": ids, "label": labels, "fold": folds})

    os.makedirs(config.OUT_DIR, exist_ok=True)
    out_path = os.path.join(config.OUT_DIR, "folds.csv")
    df.to_csv(out_path, index=False)

    print(f"Saved {len(df)} rows to {out_path}")
    print("\nClass distribution per fold:")
    print(pd.crosstab(df["fold"], df["label"]))


if __name__ == "__main__":
    main()
