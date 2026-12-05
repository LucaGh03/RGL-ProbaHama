"""Utilitare comune: seed, încărcare date, D4 TTA, metrici și validare submisie."""

from __future__ import annotations

import contextlib
import csv
import importlib.util
import os
import random
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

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


def _has_tpu_env() -> bool:
    """Verifică dacă scriptul rulează într-un mediu TPU (Kaggle / Colab)."""
    return any(os.environ.get(k) for k in ("COLAB_TPU_ADDR", "TPU_NAME", "KAGGLE_TPU_NAME")) or (
        os.environ.get("PJRT_DEVICE", "").upper() == "TPU"
    )


def _import_xla() -> Any:
    """Importă lazy torch_xla doar când este cerut sau detectat TPU."""
    try:
        import torch_xla.core.xla_model as xm  # type: ignore

        return xm
    except ImportError as exc:
        raise RuntimeError(
            "Ai selectat 'kaggle_tpu', dar 'torch_xla' nu este instalat în acest mediu!\n"
            "Pe Kaggle, activează Accelerator -> TPU VM v3-8, sau schimbă device_mode='kaggle_gpu'."
        ) from exc


def resolve_runtime(device_mode: str = "auto") -> dict[str, Any]:
    """Rezolvă mediul de rulare: 'auto', 'local_gpu', 'kaggle_gpu', 'kaggle_tpu' sau 'cpu'."""
    env_override = os.environ.get("DEVICE_MODE")
    mode = (env_override if env_override else device_mode).strip().lower()
    valid_modes = {"auto", "local_gpu", "kaggle_gpu", "kaggle_tpu", "cpu"}
    if mode not in valid_modes:
        raise ValueError(f"device_mode invalid: '{mode}'. Alege din: {sorted(valid_modes)}")

    if mode == "auto":
        if _has_tpu_env() and importlib.util.find_spec("torch_xla") is not None:
            mode = "kaggle_tpu"
        elif torch.cuda.is_available() and Path("/kaggle/input").exists():
            mode = "kaggle_gpu"
        elif torch.cuda.is_available():
            mode = "local_gpu"
        else:
            mode = "cpu"

    if mode == "kaggle_tpu":
        xm = _import_xla()
        device = xm.xla_device()
        return {
            "mode": "kaggle_tpu",
            "device": device,
            "is_xla": True,
            "xm": xm,
            "use_dp": False,
            "num_workers": 2,
            "pin_memory": False,
        }

    if mode in {"kaggle_gpu", "local_gpu"}:
        if not torch.cuda.is_available():
            print(f"[AVERTISMENT] Ai ales '{mode}', dar CUDA nu este disponibil! Trec pe CPU.")
            return {
                "mode": "cpu",
                "device": torch.device("cpu"),
                "is_xla": False,
                "xm": None,
                "use_dp": False,
                "num_workers": 0,
                "pin_memory": False,
            }
        is_kaggle = mode == "kaggle_gpu"
        return {
            "mode": mode,
            "device": torch.device("cuda"),
            "is_xla": False,
            "xm": None,
            "use_dp": is_kaggle and torch.cuda.device_count() > 1,
            "num_workers": 2 if is_kaggle else (0 if os.name == "nt" else 2),
            "pin_memory": True,
        }

    return {
        "mode": "cpu",
        "device": torch.device("cpu"),
        "is_xla": False,
        "xm": None,
        "use_dp": False,
        "num_workers": 0,
        "pin_memory": False,
    }


def get_autocast_context(device: torch.device, use_amp: bool = True) -> Any:
    """Returnează contextul autocast potrivit pentru CUDA (fp16), TPU/XLA (bf16) sau CPU."""
    if not use_amp:
        return contextlib.nullcontext()
    if device.type == "cuda":
        return torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=True)
    if device.type == "xla":
        return torch.amp.autocast(device_type="xla", dtype=torch.bfloat16, enabled=True)
    return contextlib.nullcontext()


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
            Path("/kaggle/input/data-hama"),
            Path("/kaggle/input/data_hama"),
        ]
    )

    kaggle_input = Path("/kaggle/input")
    if kaggle_input.exists():
        for train_file in sorted(kaggle_input.rglob("train.npz")):
            candidates.append(train_file.parent)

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


def find_folds_csv(data_dir: Optional[Path] = None) -> Path:
    """Caută automat folds.csv în repo sau în dataset-ul atașat pe Kaggle."""
    candidates: list[Path] = [
        PROJECT_ROOT / "data" / "folds.csv",
        Path.cwd() / "data" / "folds.csv",
    ]
    if data_dir is not None:
        candidates.append(data_dir / "folds.csv")

    kaggle_input = Path("/kaggle/input")
    if kaggle_input.exists():
        for folds_file in sorted(kaggle_input.rglob("folds.csv")):
            candidates.append(folds_file)

    for cand in candidates:
        if cand.exists():
            return cand

    searched = "\n  - ".join(str(c) for c in candidates)
    raise FileNotFoundError(
        "Nu am găsit 'folds.csv'!\n"
        "Rulează mai întâi 'python src/00_eda_folds.py' sau include folds.csv în dataset-ul Kaggle.\n"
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
    xm: Any = None,
) -> np.ndarray:
    """Rulează inferența cu D4 Test-Time Augmentation (toate cele 8 simetrii: 4 rotații x 2 flip-uri)."""
    model.eval()
    non_blocking = device.type == "cuda"
    all_logits: list[np.ndarray] = []

    for batch in loader:
        images = batch[0] if isinstance(batch, (tuple, list)) else batch
        images = images.to(device, non_blocking=non_blocking)

        with get_autocast_context(device, use_amp=use_amp):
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
        if xm is not None:
            xm.mark_step()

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
    """Generează submission.csv (aliniat la ordinea din sample_submission.csv) și îl validează strict."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    preds = np.argmax(test_logits, axis=1).astype(np.int64)
    sub = pd.DataFrame({"id": test_ids, "label": preds})

    sample_df = None
    if sample_sub_path is not None and Path(sample_sub_path).exists():
        sample_df = pd.read_csv(sample_sub_path)
        assert len(sub) == len(sample_df), f"Lungime diferită față de sample_submission: {len(sub)} vs {len(sample_df)}"
        assert set(sub["id"].tolist()) == set(sample_df["id"].tolist()), (
            "Setul de ID-uri din test.npz nu coincide cu sample_submission.csv!"
        )
        sub = sample_df[["id"]].merge(sub, on="id", how="left", validate="one_to_one")
    else:
        sub = sub.sort_values("id").reset_index(drop=True)

    sub.to_csv(out_path, index=False)

    # Re-citire și validare strictă din fișierul salvat
    df = pd.read_csv(out_path)
    assert list(df.columns) == ["id", "label"], f"Antet invalid: {list(df.columns)}"
    assert len(df) == len(test_ids), f"Număr greșit de rânduri: {len(df)} vs {len(test_ids)}"
    assert not df.isna().any().any(), "Submisia conține valori NaN!"
    assert set(df["id"].to_numpy().tolist()) == set(test_ids.tolist()), (
        "ID-urile din submisie nu corespund cu test.npz!"
    )

    if sample_df is not None:
        assert (df["id"].to_numpy() == sample_df["id"].to_numpy()).all(), (
            "Ordinea ID-urilor nu coincide cu sample_submission.csv!"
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
