"""Utilitare comune: seed, încărcare date, D4 TTA, metrici și validare submisie."""

from __future__ import annotations

import csv
import os
import random
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, confusion_matrix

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

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def seed_everything(seed: int = 42) -> None:
    """Fixează toate seed-urile pentru reproductibilitate completă."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def find_data_dir(custom_dir: Optional[str] = None) -> Path:
    """Caută automat folderul care conține train.npz și test.npz (local sau pe Kaggle)."""
    candidates: list[Path] = []
    if custom_dir:
        candidates.append(Path(custom_dir))

    candidates.extend(
        [
            PROJECT_ROOT / "data",
            Path.cwd() / "data",
            Path.cwd().parent / "data",
            Path("/kaggle/input/proba-hama"),
        ]
    )

    kaggle_input = Path("/kaggle/input")
    if kaggle_input.exists():
        for sub in sorted(kaggle_input.iterdir()):
            if sub.is_dir():
                candidates.append(sub)

    for cand in candidates:
        if (cand / "train.npz").exists() and (cand / "test.npz").exists():
            return cand

    searched = "\n  - ".join(str(c) for c in candidates)
    raise FileNotFoundError(
        "Nu am găsit 'train.npz' și 'test.npz'!\n"
        "Descarcă fișierele competiției de pe Kaggle și pune-le în folderul 'data/' "
        f"(ex: {PROJECT_ROOT / 'data'}).\n"
        f"Am căutat în:\n  - {searched}"
    )


def load_npz_data(data_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Încarcă train.npz și test.npz în RAM."""
    train_npz = np.load(data_dir / "train.npz")
    X_train = train_npz["images"]
    y_train = train_npz["labels"].squeeze().astype(np.int64)
    train_ids = train_npz["ids"].squeeze()

    test_npz = np.load(data_dir / "test.npz")
    X_test = test_npz["images"]
    test_ids = test_npz["ids"].squeeze()

    return X_train, y_train, train_ids, X_test, test_ids


def softmax_np(logits: np.ndarray) -> np.ndarray:
    """Softmax numeric stabil pe un array 2D (N, C)."""
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp_x = np.exp(shifted)
    return exp_x / np.sum(exp_x, axis=1, keepdims=True)


@torch.no_grad()
def d4_tta_predict(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    use_amp: bool = True,
    use_tta: bool = True,
) -> np.ndarray:
    """Rulează inferența cu D4 Test-Time Augmentation (toate cele 8 simetrii: 4 rotații x 2 flip-uri)."""
    model.eval()
    amp_enabled = use_amp and device.type == "cuda"
    all_logits: list[np.ndarray] = []

    for batch in loader:
        images = batch[0] if isinstance(batch, (tuple, list)) else batch
        images = images.to(device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
            if not use_tta:
                logits = model(images)
            else:
                flipped = torch.flip(images, dims=[3])
                preds_sum = None
                for k in range(4):
                    out1 = model(torch.rot90(images, k=k, dims=[2, 3]))
                    out2 = model(torch.rot90(flipped, k=k, dims=[2, 3]))
                    batch_sum = out1 + out2
                    preds_sum = batch_sum if preds_sum is None else (preds_sum + batch_sum)
                logits = preds_sum / 8.0

        all_logits.append(logits.float().cpu().numpy())

    return np.concatenate(all_logits, axis=0).astype(np.float32)


def evaluate_and_report(y_true: np.ndarray, logits: np.ndarray, title: str = "Evaluare OOF") -> float:
    """Calculează OOF Accuracy, acuratețea per clasă și afișează Confusion Matrix."""
    preds = np.argmax(logits, axis=1)
    acc = float(accuracy_score(y_true, preds))

    print(f"\n{'=' * 65}")
    print(f"{title} | Accuracy: {acc:.4f} ({acc * 100:.2f}%) | N={len(y_true)}")
    print(f"{'=' * 65}")

    cm = confusion_matrix(y_true, preds, labels=list(range(len(CLASS_NAMES))))
    short_names = [f"{i}:{name[:6]}" for i, name in enumerate(CLASS_NAMES)]
    cm_df = pd.DataFrame(cm, index=short_names, columns=short_names)
    print("\nConfusion Matrix (rând = real, coloană = prezis):")
    print(cm_df.to_string())

    print("\nAcuratețe per clasă:")
    for i, name in enumerate(CLASS_NAMES):
        total_c = int(cm[i].sum())
        correct_c = int(cm[i, i])
        acc_c = (correct_c / total_c) if total_c > 0 else 0.0
        print(f"  [{i}] {name:<22s}: {acc_c:.4f} ({correct_c}/{total_c})")

    return acc


def save_and_validate_submission(
    test_ids: np.ndarray,
    test_logits: np.ndarray,
    out_path: str | Path,
    sample_sub_path: Optional[str | Path] = None,
) -> Path:
    """Generează submission.csv și îl validează strict conform regulamentului competiției."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    preds = np.argmax(test_logits, axis=1).astype(np.int64)
    sub = pd.DataFrame({"id": test_ids, "label": preds})
    sub.to_csv(out_path, index=False)

    # Re-citire și validare strictă din fișierul salvat
    df = pd.read_csv(out_path)
    assert list(df.columns) == ["id", "label"], f"Antet invalid: {list(df.columns)}"
    assert len(df) == len(test_ids), f"Număr greșit de rânduri: {len(df)} vs {len(test_ids)}"
    assert not df.isna().any().any(), "Submisia conține valori NaN!"
    assert (df["id"].to_numpy() == test_ids).all(), "ID-urile din submisie nu corespund cu test.npz!"

    if sample_sub_path is not None and Path(sample_sub_path).exists():
        sample_df = pd.read_csv(sample_sub_path)
        assert len(df) == len(sample_df), f"Lungime diferită față de sample_submission: {len(df)} vs {len(sample_df)}"
        assert (df["id"].to_numpy() == sample_df["id"].to_numpy()).all(), (
            "ID-urile nu coincid cu sample_submission.csv!"
        )

    labels_series = df["label"]
    assert pd.api.types.is_integer_dtype(labels_series), f"Etichetele nu sunt întregi: {labels_series.dtype}"
    unique_vals = set(labels_series.unique().tolist())
    assert unique_vals.issubset(set(range(8))), f"Valori invalide în label: {unique_vals}"

    print(f"\n[OK] Submisie salvată și validată cu succes: {out_path}")
    print("Distribuție predicții test:")
    counts = labels_series.value_counts().sort_index()
    for cls_idx in range(8):
        cnt = int(counts.get(cls_idx, 0))
        pct = 100.0 * cnt / len(df)
        print(f"  [{cls_idx}] {CLASS_NAMES[cls_idx]:<22s}: {cnt:5d} ({pct:5.2f}%)")

    return out_path


def log_experiment(
    exp_name: str,
    model_name: str,
    img_size: int,
    folds_run: list[int],
    oof_acc: float,
    notes: str = "",
    log_path: str | Path = PROJECT_ROOT / "experiments.csv",
) -> None:
    """Adaugă un rând în experiments.csv pentru evidența rulărilor."""
    log_path = Path(log_path)
    file_exists = log_path.exists()
    with log_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["timestamp", "exp_name", "model_name", "img_size", "folds", "oof_acc", "notes"])
        writer.writerow(
            [
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                exp_name,
                model_name,
                img_size,
                ",".join(str(x) for x in folds_run),
                f"{oof_acc:.5f}",
                notes,
            ]
        )
