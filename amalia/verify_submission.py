"""
Local CPU verification utility for proba-hama submissions (AGENT_RULES.md Section 6).
Usage:
    python verify_submission.py <path_to_submission.csv>
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

CLASS_NAMES = [
    "basophil",
    "eosinophil",
    "erythroblast",
    "immature_granulocyte",
    "lymphocyte",
    "monocyte",
    "neutrophil",
    "platelet",
]


def verify(sub_path: Path, data_dir: Path = Path("data")) -> None:
    assert sub_path.exists(), f"Submission file not found: {sub_path}"
    sub = pd.read_csv(sub_path)
    sample_sub = pd.read_csv(data_dir / "sample_submission.csv")
    y_train = np.load(data_dir / "train.npz", allow_pickle=True)["labels"].reshape(-1)

    assert list(sub.columns) == ["id", "label"], f"Invalid columns: {list(sub.columns)}"
    assert len(sub) == 5128, f"Expected 5128 rows, got {len(sub)}"
    assert sub.isnull().sum().sum() == 0, f"NaNs found:\n{sub.isnull().sum()}"
    assert np.issubdtype(sub["label"].dtype, np.integer), f"label dtype is not integer: {sub['label'].dtype}"
    assert np.array_equal(sub["id"].values, sample_sub["id"].values), "ID mismatch with sample_submission.csv!"
    assert set(sub["label"].unique()).issubset(set(range(8))), f"Invalid labels: {sorted(sub['label'].unique())}"

    print(f"VERIFICATION PASSED: {sub_path}")
    print(f"{'Class':<24} {'Train %':>9} {'Pred %':>9} {'Diff %':>8} {'Pred Count':>11}")
    max_diff = 0.0
    for c in range(8):
        tr_pct = 100.0 * (y_train == c).mean()
        pr_cnt = int((sub["label"] == c).sum())
        pr_pct = 100.0 * pr_cnt / len(sub)
        diff = pr_pct - tr_pct
        max_diff = max(max_diff, abs(diff))
        print(f"{c}: {CLASS_NAMES[c]:<21} {tr_pct:8.2f}% {pr_pct:8.2f}% {diff:+7.2f}% {pr_cnt:11d}")
    print(f"Max absolute class-proportion deviation vs train: {max_diff:.2f}%")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python verify_submission.py <path_to_submission.csv>")
        sys.exit(1)
    verify(Path(sys.argv[1]))
