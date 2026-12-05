"""
Stage 1 Baseline: 5-Fold StratifiedGroupKFold ConvNeXt-Tiny (128x128) for proba-hama (BloodMNIST).

Features:
- Leakage-free 5-fold StratifiedGroupKFold grouped by exact image MD5 hash.
- Bicubic upscaling (28x28 -> 128x128) with microscopy-appropriate D4 symmetries + mild color jitter.
- AdamW + Cosine Annealing LR with linear warmup, Label Smoothing (0.05), AMP (FP16), and EMA.
- Full 8x D4 Dihedral TTA for both OOF validation and test inference.
- Saves OOF/test probabilities & logits (test aligned to sorted id 0..5127) and verified submission.csv.
- Supports `--sanity-check` on local CPU (without PyTorch) to verify data, CV splits, and ID mapping.
"""

import argparse
import copy
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold

# =============================================================================
# Configuration
# =============================================================================
EXP_NAME = "convnext_tiny_128"
MODEL_NAME = "convnext_tiny.fb_in22k_ft_in1k"
FALLBACK_MODEL_NAME = "convnext_tiny"

SEED = 42
N_FOLDS = 5
NUM_CLASSES = 8
IMG_SIZE = 128

BATCH_SIZE = 64
EPOCHS = 25
WARMUP_EPOCHS = 2
LR = 2e-4
MIN_LR = 1e-6
WEIGHT_DECAY = 1e-2
LABEL_SMOOTHING = 0.05
DROP_PATH_RATE = 0.1
EMA_DECAY = 0.997
GRAD_CLIP_NORM = 1.0
NUM_WORKERS = 2
USE_TTA = True

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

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


# =============================================================================
# Reproducibility & Paths
# =============================================================================
def seed_everything(seed: int = SEED) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True
    except ImportError:
        pass


def resolve_paths():
    kaggle_root = Path("/kaggle/input")
    if kaggle_root.exists():
        matches = list(kaggle_root.rglob("train.npz"))
        if matches:
            data_dir = matches[0].parent
            out_dir = Path("/kaggle/working")
            out_dir.mkdir(parents=True, exist_ok=True)
            print(f"Resolved Kaggle data_dir: {data_dir}")
            return data_dir, out_dir
        raise FileNotFoundError(
            f"Could not find train.npz under {kaggle_root}. Contents: {list(kaggle_root.rglob('*'))[:20]}"
        )
    data_dir = Path("data")
    out_dir = Path("output") / EXP_NAME
    out_dir.mkdir(parents=True, exist_ok=True)
    return data_dir, out_dir


def load_competition_data(data_dir: Path):
    train_npz = np.load(data_dir / "train.npz", allow_pickle=True)
    test_npz = np.load(data_dir / "test.npz", allow_pickle=True)
    sample_sub = pd.read_csv(data_dir / "sample_submission.csv")

    X_train = train_npz["images"]
    y_train = train_npz["labels"].reshape(-1).astype(np.int64)
    train_ids = train_npz["ids"].reshape(-1).astype(np.int64)

    X_test = test_npz["images"]
    test_ids = test_npz["ids"].reshape(-1).astype(np.int64)

    return X_train, y_train, train_ids, X_test, test_ids, sample_sub


def make_cv_folds(X_train: np.ndarray, y_train: np.ndarray, n_splits: int = N_FOLDS, seed: int = SEED):
    groups = np.array([hashlib.md5(img.tobytes()).hexdigest() for img in X_train])
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = np.full(len(y_train), -1, dtype=np.int64)
    for fold, (tr_idx, va_idx) in enumerate(sgkf.split(X_train, y_train, groups)):
        folds[va_idx] = fold
        # Strict leakage assertion: no exact duplicate image across train and val
        overlap = set(groups[tr_idx]).intersection(set(groups[va_idx]))
        assert len(overlap) == 0, f"Group leakage detected in fold {fold}: {len(overlap)} overlapping hashes!"
    assert (folds >= 0).all(), "Unassigned samples in CV split!"
    return folds, groups


def build_and_verify_submission(
    test_probs_raw_order: np.ndarray,
    test_ids: np.ndarray,
    sample_sub: pd.DataFrame,
    y_train: np.ndarray,
    save_path: Path,
):
    """Align test predictions to sorted id order (0..5127), verify all competition rules, and save CSV."""
    sort_idx = np.argsort(test_ids)
    sorted_ids = test_ids[sort_idx]
    sorted_probs = test_probs_raw_order[sort_idx]
    sorted_preds = sorted_probs.argmax(axis=1).astype(np.int64)

    sub = pd.DataFrame({"id": sorted_ids, "label": sorted_preds})

    # Mandatory pre-submission checks (AGENT_RULES.md Section 6)
    assert list(sub.columns) == ["id", "label"], f"Invalid columns: {list(sub.columns)}"
    assert len(sub) == 5128, f"Expected 5128 rows, got {len(sub)}"
    assert sub.isnull().sum().sum() == 0, "NaNs found in submission!"
    assert np.array_equal(sub["id"].values, sample_sub["id"].values), "ID mismatch with sample_submission.csv!"
    assert set(sub["label"].unique()).issubset(set(range(NUM_CLASSES))), "Labels outside 0..7!"

    sub.to_csv(save_path, index=False)

    # Compare predicted distribution against training priors
    print("\n=== SUBMISSION DISTRIBUTION CHECK ===")
    print(f"{'Class':<24} {'Train %':>9} {'Pred %':>9} {'Pred Count':>11}")
    for c in range(NUM_CLASSES):
        tr_pct = 100.0 * (y_train == c).mean()
        pr_cnt = int((sorted_preds == c).sum())
        pr_pct = 100.0 * pr_cnt / len(sorted_preds)
        print(f"{c}: {CLASS_NAMES[c]:<21} {tr_pct:8.2f}% {pr_pct:8.2f}% {pr_cnt:11d}")

    return sub, sorted_probs, sort_idx


def run_local_sanity_check():
    """Fast CPU-only sanity check verifying data, CV split, duplicate isolation, and ID alignment."""
    print("=== RUNNING LOCAL CPU SANITY CHECK ===")
    seed_everything(SEED)
    data_dir, out_dir = resolve_paths()
    X_train, y_train, train_ids, X_test, test_ids, sample_sub = load_competition_data(data_dir)
    folds, groups = make_cv_folds(X_train, y_train, N_FOLDS, SEED)

    print(f"Loaded X_train={X_train.shape}, X_test={X_test.shape}, unique_groups={len(np.unique(groups))}")
    for f in range(N_FOLDS):
        va_mask = folds == f
        counts = np.bincount(y_train[va_mask], minlength=NUM_CLASSES)
        print(f"  Fold {f}: n_val={va_mask.sum():4d} | class_counts={counts.tolist()}")

    # Test submission alignment with dummy probabilities
    rng = np.random.default_rng(SEED)
    dummy_probs = rng.dirichlet(np.bincount(y_train) / 100.0, size=len(X_test)).astype(np.float32)
    dummy_path = out_dir / "sanity_submission.csv"
    sub, sorted_probs, _ = build_and_verify_submission(dummy_probs, test_ids, sample_sub, y_train, dummy_path)
    assert sorted_probs.shape == (5128, NUM_CLASSES)
    print(f"\nSanity check PASSED! Dummy submission verified at {dummy_path}")


# =============================================================================
# Deep Learning Pipeline (Executed on Kaggle GPU)
# =============================================================================
def run_training():
    import timm
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from PIL import Image
    from torch.utils.data import DataLoader, Dataset
    from torchvision import transforms
    from torchvision.transforms import InterpolationMode

    seed_everything(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== {EXP_NAME} | Device: {device} ===")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)} | PyTorch: {torch.__version__} | timm: {timm.__version__}")

    data_dir, out_dir = resolve_paths()
    X_train, y_train, train_ids, X_test, test_ids, sample_sub = load_competition_data(data_dir)
    folds, _ = make_cv_folds(X_train, y_train, N_FOLDS, SEED)

    # -------------------------------------------------------------------------
    # Dataset & Transforms
    # -------------------------------------------------------------------------
    class RandomRot90:
        def __call__(self, img):
            k = random.randint(0, 3)
            if k == 0:
                return img
            return img.rotate(90 * k)

    train_transform = transforms.Compose([
        RandomRot90(),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.RandomResizedCrop(
            IMG_SIZE,
            scale=(0.88, 1.0),
            ratio=(0.95, 1.05),
            interpolation=InterpolationMode.BICUBIC,
        ),
        transforms.ColorJitter(brightness=0.10, contrast=0.10, saturation=0.10, hue=0.02),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    val_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE), interpolation=InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    class BloodDataset(Dataset):
        def __init__(self, images: np.ndarray, labels: np.ndarray = None, transform=None):
            self.images = images
            self.labels = labels
            self.transform = transform

        def __len__(self):
            return len(self.images)

        def __getitem__(self, idx):
            img = Image.fromarray(self.images[idx])
            if self.transform is not None:
                img = self.transform(img)
            if self.labels is not None:
                return img, int(self.labels[idx])
            return img

    # -------------------------------------------------------------------------
    # EMA Wrapper (with early decay warmup so EMA tracks early epochs cleanly)
    # -------------------------------------------------------------------------
    class ModelEMA:
        def __init__(self, model: nn.Module, decay: float = EMA_DECAY):
            self.ema = copy.deepcopy(model).eval()
            self.decay = decay
            self.updates = 0
            for p in self.ema.parameters():
                p.requires_grad_(False)

        @torch.no_grad()
        def update(self, model: nn.Module):
            self.updates += 1
            d = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
            msd = model.state_dict()
            for k, v in self.ema.state_dict().items():
                if v.dtype.is_floating_point:
                    v.mul_(d).add_(msd[k].detach(), alpha=1.0 - d)
                else:
                    v.copy_(msd[k])

    # -------------------------------------------------------------------------
    # Model & Inference Helpers
    # -------------------------------------------------------------------------
    def build_model():
        try:
            model = timm.create_model(
                MODEL_NAME,
                pretrained=True,
                num_classes=NUM_CLASSES,
                drop_path_rate=DROP_PATH_RATE,
            )
        except Exception as e:
            print(f"Warning: failed to load {MODEL_NAME} ({e}); falling back to {FALLBACK_MODEL_NAME}")
            model = timm.create_model(
                FALLBACK_MODEL_NAME,
                pretrained=True,
                num_classes=NUM_CLASSES,
                drop_path_rate=DROP_PATH_RATE,
            )
        return model.to(device)

    @torch.no_grad()
    def evaluate_loader(model: nn.Module, loader: DataLoader, criterion: nn.Module):
        model.eval()
        total_loss = 0.0
        correct = 0
        total = 0
        for images, targets in loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
                logits = model(images)
                loss = criterion(logits, targets)
            total_loss += loss.item() * targets.size(0)
            correct += (logits.argmax(dim=1) == targets).sum().item()
            total += targets.size(0)
        return total_loss / total, correct / total

    @torch.no_grad()
    def predict_loader(model: nn.Module, loader: DataLoader, use_tta: bool = True):
        model.eval()
        all_probs = []
        all_logits = []
        for batch in loader:
            images = batch[0] if isinstance(batch, (list, tuple)) else batch
            images = images.to(device, non_blocking=True)

            if not use_tta:
                with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
                    logits = model(images)
                probs = F.softmax(logits.float(), dim=1)
                all_logits.append(logits.float().cpu().numpy())
                all_probs.append(probs.cpu().numpy())
            else:
                # Full 8x D4 dihedral symmetry group: 4 rotations x 2 flips
                tta_probs = None
                tta_logits = None
                for flip in (False, True):
                    x_f = torch.flip(images, dims=[3]) if flip else images
                    for k in range(4):
                        x_aug = torch.rot90(x_f, k=k, dims=[2, 3]) if k > 0 else x_f
                        with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
                            logits = model(x_aug).float()
                        probs = F.softmax(logits, dim=1)
                        if tta_probs is None:
                            tta_probs = probs
                            tta_logits = logits
                        else:
                            tta_probs += probs
                            tta_logits += logits
                tta_probs /= 8.0
                tta_logits /= 8.0
                all_probs.append(tta_probs.cpu().numpy())
                all_logits.append(tta_logits.cpu().numpy())

        return np.concatenate(all_probs, axis=0), np.concatenate(all_logits, axis=0)

    # -------------------------------------------------------------------------
    # 5-Fold Cross-Validation Loop
    # -------------------------------------------------------------------------
    oof_probs_no_tta = np.zeros((len(X_train), NUM_CLASSES), dtype=np.float32)
    oof_probs_tta = np.zeros((len(X_train), NUM_CLASSES), dtype=np.float32)
    oof_logits_tta = np.zeros((len(X_train), NUM_CLASSES), dtype=np.float32)

    test_probs_tta = np.zeros((len(X_test), NUM_CLASSES), dtype=np.float32)
    test_logits_tta = np.zeros((len(X_test), NUM_CLASSES), dtype=np.float32)

    test_ds = BloodDataset(X_test, labels=None, transform=val_transform)
    test_loader = DataLoader(
        test_ds,
        batch_size=BATCH_SIZE * 2,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
    )

    fold_summaries = []
    start_time = time.time()

    for fold in range(N_FOLDS):
        fold_t0 = time.time()
        seed_everything(SEED + fold)
        tr_idx = np.where(folds != fold)[0]
        va_idx = np.where(folds == fold)[0]

        tr_ds = BloodDataset(X_train[tr_idx], y_train[tr_idx], transform=train_transform)
        va_ds = BloodDataset(X_train[va_idx], y_train[va_idx], transform=val_transform)

        tr_loader = DataLoader(
            tr_ds,
            batch_size=BATCH_SIZE,
            shuffle=True,
            num_workers=NUM_WORKERS,
            pin_memory=True,
            drop_last=True,
        )
        va_loader = DataLoader(
            va_ds,
            batch_size=BATCH_SIZE * 2,
            shuffle=False,
            num_workers=NUM_WORKERS,
            pin_memory=True,
        )

        model = build_model()
        ema = ModelEMA(model, decay=EMA_DECAY)
        criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)
        val_criterion = nn.CrossEntropyLoss()

        optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        total_steps = EPOCHS * len(tr_loader)
        warmup_steps = WARMUP_EPOCHS * len(tr_loader)

        def lr_lambda(step):
            if step < warmup_steps:
                return float(step + 1) / float(max(1, warmup_steps))
            progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
            cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
            return (MIN_LR / LR) + (1.0 - MIN_LR / LR) * cosine

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        scaler = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())

        best_val_acc = -1.0
        best_val_loss = float("inf")
        best_epoch = -1
        best_train_acc = 0.0
        best_state = None

        print(f"\n========== Fold {fold + 1}/{N_FOLDS} (train={len(tr_idx)}, val={len(va_idx)}) ==========")
        for epoch in range(1, EPOCHS + 1):
            model.train()
            tr_loss_sum = 0.0
            tr_correct = 0
            tr_total = 0

            for images, targets in tr_loader:
                images = images.to(device, non_blocking=True)
                targets = targets.to(device, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
                    logits = model(images)
                    loss = criterion(logits, targets)

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                ema.update(model)

                tr_loss_sum += loss.item() * targets.size(0)
                tr_correct += (logits.detach().argmax(dim=1) == targets).sum().item()
                tr_total += targets.size(0)

            tr_loss = tr_loss_sum / tr_total
            tr_acc = tr_correct / tr_total
            va_loss_raw, va_acc_raw = evaluate_loader(model, va_loader, val_criterion)
            va_loss_ema, va_acc_ema = evaluate_loader(ema.ema, va_loader, val_criterion)
            gap = tr_acc - va_acc_ema

            # Select checkpoint strictly by EMA Val Accuracy (tie-break by lower EMA Val Loss)
            improved = (va_acc_ema > best_val_acc) or (
                va_acc_ema == best_val_acc and va_loss_ema < best_val_loss
            )
            if improved:
                best_val_acc = va_acc_ema
                best_val_loss = va_loss_ema
                best_epoch = epoch
                best_train_acc = tr_acc
                best_state = copy.deepcopy(ema.ema.state_dict())

            if epoch in (1, 5, 10, 15, 20, EPOCHS) or improved:
                mark = " *" if improved else ""
                print(
                    f"Ep {epoch:02d}/{EPOCHS} | "
                    f"tr_loss={tr_loss:.4f} tr_acc={tr_acc:.4f} | "
                    f"va_raw={va_acc_raw:.4f} va_ema={va_acc_ema:.4f} va_loss={va_loss_ema:.4f} | "
                    f"gap={gap:+.4f}{mark}"
                )

        # Load best EMA weights for OOF & test prediction
        ema.ema.load_state_dict(best_state)
        va_probs_no_tta, _ = predict_loader(ema.ema, va_loader, use_tta=False)
        va_probs_tta, va_logits_tta = predict_loader(ema.ema, va_loader, use_tta=USE_TTA)

        oof_probs_no_tta[va_idx] = va_probs_no_tta
        oof_probs_tta[va_idx] = va_probs_tta
        oof_logits_tta[va_idx] = va_logits_tta

        fold_acc_no_tta = accuracy_score(y_train[va_idx], va_probs_no_tta.argmax(axis=1))
        fold_acc_tta = accuracy_score(y_train[va_idx], va_probs_tta.argmax(axis=1))

        te_probs_fold, te_logits_fold = predict_loader(ema.ema, test_loader, use_tta=USE_TTA)
        test_probs_tta += te_probs_fold / N_FOLDS
        test_logits_tta += te_logits_fold / N_FOLDS

        elapsed = time.time() - fold_t0
        print(
            f"--> Fold {fold + 1} Best Ep={best_epoch:02d} | "
            f"Best Train Acc={best_train_acc:.4f} | "
            f"Val No-TTA={fold_acc_no_tta:.5f} | Val 8x-TTA={fold_acc_tta:.5f} | "
            f"Time={elapsed:.1f}s"
        )
        fold_summaries.append({
            "fold": fold,
            "best_epoch": best_epoch,
            "best_train_acc": float(best_train_acc),
            "val_acc_no_tta": float(fold_acc_no_tta),
            "val_acc_tta": float(fold_acc_tta),
            "val_loss_ema": float(best_val_loss),
            "train_val_gap": float(best_train_acc - fold_acc_no_tta),
            "elapsed_sec": float(elapsed),
        })

        # Free GPU memory cleanly between folds
        del model, ema, optimizer, scheduler, best_state
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # -------------------------------------------------------------------------
    # Full OOF Evaluation & Diagnostics
    # -------------------------------------------------------------------------
    oof_acc_no_tta = accuracy_score(y_train, oof_probs_no_tta.argmax(axis=1))
    oof_acc_tta = accuracy_score(y_train, oof_probs_tta.argmax(axis=1))
    oof_preds = oof_probs_tta.argmax(axis=1)

    total_time = time.time() - start_time
    print("\n" + "=" * 72)
    print(f"FINAL OOF ACCURACY ({EXP_NAME}):")
    print(f"  OOF Accuracy (No TTA):  {oof_acc_no_tta:.5f} ({int((oof_probs_no_tta.argmax(1) == y_train).sum())}/{len(y_train)})")
    print(f"  OOF Accuracy (8x TTA):  {oof_acc_tta:.5f} ({int((oof_preds == y_train).sum())}/{len(y_train)})")
    print(f"  Total Runtime:          {total_time / 60.0:.2f} min")
    print("=" * 72)

    print("\n=== PER-CLASS CLASSIFICATION REPORT (OOF 8x TTA) ===")
    print(classification_report(y_train, oof_preds, target_names=CLASS_NAMES, digits=4))

    cm = confusion_matrix(y_train, oof_preds)
    print("=== CONFUSION MATRIX (Rows=True, Cols=Pred) ===")
    print(cm)

    # -------------------------------------------------------------------------
    # Save Submission, OOF/Test Arrays (Test Aligned to Sorted ID 0..5127), Metrics
    # -------------------------------------------------------------------------
    sub_path = out_dir / "submission.csv"
    _, sorted_test_probs, sort_idx = build_and_verify_submission(
        test_probs_tta, test_ids, sample_sub, y_train, sub_path
    )
    sorted_test_logits = test_logits_tta[sort_idx]

    np.save(out_dir / f"oof_probs_{EXP_NAME}.npy", oof_probs_tta.astype(np.float32))
    np.save(out_dir / f"oof_logits_{EXP_NAME}.npy", oof_logits_tta.astype(np.float32))
    np.save(out_dir / f"test_probs_{EXP_NAME}.npy", sorted_test_probs.astype(np.float32))
    np.save(out_dir / f"test_logits_{EXP_NAME}.npy", sorted_test_logits.astype(np.float32))

    metrics = {
        "exp_name": EXP_NAME,
        "model_name": MODEL_NAME,
        "img_size": IMG_SIZE,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "lr": LR,
        "label_smoothing": LABEL_SMOOTHING,
        "oof_acc_no_tta": float(oof_acc_no_tta),
        "oof_acc_tta": float(oof_acc_tta),
        "total_time_min": float(total_time / 60.0),
        "folds": fold_summaries,
        "confusion_matrix": cm.tolist(),
    }
    with open(out_dir / f"metrics_{EXP_NAME}.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"\nSaved verified submission to {sub_path} and artifacts to {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sanity-check", action="store_true", help="Run fast CPU sanity check without PyTorch")
    args, _ = parser.parse_known_args()
    if args.sanity_check:
        run_local_sanity_check()
    else:
        run_training()
