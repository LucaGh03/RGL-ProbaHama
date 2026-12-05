import hashlib
from collections import Counter, defaultdict
import numpy as np
import pandas as pd


CLASS_NAMES = {
    0: "basophil",
    1: "eosinophil",
    2: "erythroblast",
    3: "immature_granulocyte",
    4: "lymphocyte",
    5: "monocyte",
    6: "neutrophil",
    7: "platelet",
}


def hash_images(images: np.ndarray):
    return [hashlib.md5(img.tobytes()).hexdigest() for img in images]


def main():
    train = np.load("data/train.npz", allow_pickle=True)
    test = np.load("data/test.npz", allow_pickle=True)
    sub = pd.read_csv("data/sample_submission.csv")

    print("=== NPZ KEYS ===")
    print("train.npz keys:", list(train.keys()))
    print("test.npz keys:", list(test.keys()))

    X_train = train["images"]
    y_train = train["labels"]
    train_ids = train["ids"]

    X_test = test["images"]
    test_ids = test["ids"]

    print("\n=== SHAPES, DTYPES & RANGES ===")
    print(f"X_train: shape={X_train.shape}, dtype={X_train.dtype}, min={X_train.min()}, max={X_train.max()}")
    print(f"y_train: shape={y_train.shape}, dtype={y_train.dtype}, unique={np.unique(y_train)}")
    print(f"train_ids: shape={train_ids.shape}, dtype={train_ids.dtype}, min={train_ids.min()}, max={train_ids.max()}")
    print(f"X_test:  shape={X_test.shape}, dtype={X_test.dtype}, min={X_test.min()}, max={X_test.max()}")
    print(f"test_ids:  shape={test_ids.shape}, dtype={test_ids.dtype}, min={test_ids.min()}, max={test_ids.max()}")

    y_flat = y_train.reshape(-1)
    print("\n=== PIXEL CHANNEL STATS (0-255 and 0-1) ===")
    tr_mean = X_train.mean(axis=(0, 1, 2))
    tr_std = X_train.std(axis=(0, 1, 2))
    te_mean = X_test.mean(axis=(0, 1, 2))
    te_std = X_test.std(axis=(0, 1, 2))
    print(f"Train RGB mean (0-255): {tr_mean.round(3)} | (0-1): {(tr_mean/255).round(4)}")
    print(f"Train RGB std  (0-255): {tr_std.round(3)} | (0-1): {(tr_std/255).round(4)}")
    print(f"Test  RGB mean (0-255): {te_mean.round(3)} | (0-1): {(te_mean/255).round(4)}")
    print(f"Test  RGB std  (0-255): {te_std.round(3)} | (0-1): {(te_std/255).round(4)}")

    print("\n=== CLASS DISTRIBUTION ===")
    counts = Counter(y_flat.tolist())
    total = len(y_flat)
    for c in sorted(counts):
        pct = 100.0 * counts[c] / total
        print(f"  Class {c} ({CLASS_NAMES[c]:20s}): {counts[c]:5d} ({pct:5.2f}%)")
    max_c = max(counts.values())
    min_c = min(counts.values())
    print(f"Total train samples: {total} | Imbalance ratio (max/min): {max_c / min_c:.2f}x")

    print("\n=== ID STRUCTURE ANALYSIS ===")
    print("First 10 train_ids:", train_ids[:10])
    print("Last 10 train_ids:", train_ids[-10:])
    print("train_ids unique count:", len(np.unique(train_ids)))
    print("train_ids strictly increasing:", bool(np.all(np.diff(train_ids) > 0)) if np.issubdtype(train_ids.dtype, np.number) else "N/A")
    print("First 10 test_ids:", test_ids[:10])
    print("Last 10 test_ids:", test_ids[-10:])
    print("test_ids unique count:", len(np.unique(test_ids)))
    print("test_ids strictly increasing:", bool(np.all(np.diff(test_ids) > 0)) if np.issubdtype(test_ids.dtype, np.number) else "N/A")
    overlap_ids = set(train_ids.tolist()).intersection(set(test_ids.tolist()))
    print("Overlap between train_ids and test_ids:", len(overlap_ids))

    # Check if label order correlates with train_ids / index
    if np.issubdtype(train_ids.dtype, np.number):
        df_id = pd.DataFrame({"id": train_ids, "label": y_flat})
        print("\nMean/min/max train_id per class:")
        print(df_id.groupby("label")["id"].agg(["count", "min", "mean", "max"]).to_string())
        # Check runs of consecutive identical labels
        runs = np.sum(y_flat[1:] != y_flat[:-1]) + 1
        print(f"Number of label transitions + 1 (runs): {runs} out of {len(y_flat)} samples")

    print("\n=== EXACT DUPLICATE IMAGE ANALYSIS ===")
    tr_hashes = hash_images(X_train)
    te_hashes = hash_images(X_test)
    tr_hash_counts = Counter(tr_hashes)
    te_hash_counts = Counter(te_hashes)

    tr_dup_groups = {h: c for h, c in tr_hash_counts.items() if c > 1}
    te_dup_groups = {h: c for h, c in te_hash_counts.items() if c > 1}
    print(f"Unique train images: {len(tr_hash_counts)} / {len(X_train)} (duplicate groups: {len(tr_dup_groups)}, extra copies: {len(X_train) - len(tr_hash_counts)})")
    print(f"Unique test  images: {len(te_hash_counts)} / {len(X_test)} (duplicate groups: {len(te_dup_groups)}, extra copies: {len(X_test) - len(te_hash_counts)})")

    # Check label consistency among train duplicates
    hash_to_labels = defaultdict(set)
    for h, y in zip(tr_hashes, y_flat):
        hash_to_labels[h].add(int(y))
    conflicting = [h for h, ys in hash_to_labels.items() if len(ys) > 1]
    print(f"Train duplicate groups with conflicting labels: {len(conflicting)}")

    cross_hashes = set(tr_hash_counts.keys()).intersection(set(te_hash_counts.keys()))
    print(f"Exact duplicates between train and test (unique hashes): {len(cross_hashes)}")
    if cross_hashes:
        n_test_in_train = sum(1 for h in te_hashes if h in tr_hash_counts)
        print(f"Number of test samples matching a train image exactly: {n_test_in_train}")

    print("\n=== SAMPLE SUBMISSION ===")
    print("Columns:", list(sub.columns))
    print("Shape:", sub.shape)
    print("Dtypes:\n", sub.dtypes)
    print("Nulls:\n", sub.isnull().sum())
    print("Head:\n", sub.head(5).to_string(index=False))
    print("Tail:\n", sub.tail(5).to_string(index=False))
    ids_match = np.array_equal(sub["id"].values, test_ids) if "id" in sub.columns else False
    print("sample_submission['id'] exact match with test_ids:", ids_match)


if __name__ == "__main__":
    main()
