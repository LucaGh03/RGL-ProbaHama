"""
Stage 2 Model (Family B - Hierarchical Vision Transformer):
5-Fold StratifiedGroupKFold Swin-Small (224x224) for proba-hama (BloodMNIST).

High-throughput 2-GPU Parallel-Fold Architecture (3.5x-4x faster on Kaggle T4 x2):
- Eliminates nn.DataParallel PCIe weight-broadcast overhead by running Folds [0,1,2] on cuda:0
  and Folds [3,4] on cuda:1 simultaneously in two threads (PyTorch CUDA ops release the GIL).
- Pre-loads compact 28x28 tensors directly in RAM (112 MB total) -> zero DataLoader bottleneck.
- GPU-side bicubic upscaling (28x28 -> 224x224) + scale-matched microscopy augmentations
  (lossless D4 + continuous 360-deg reflect-padded affine + conservative Giemsa stain jitter).
- 22 epochs (2 warmup + 16 Mixup + 4 hard-label cooldown), ViT weight-decay exclusion, EMA (0.994).
- Exact same SEED=42 StratifiedGroupKFold MD5 split (3b1cd365782f0f48a9fa064f9f83462b) as Stage 1 & Colab.
"""

import argparse
import copy
import hashlib
import json
import math
import os
import random
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold

# =============================================================================
# Configuration
# =============================================================================
EXP_NAME = "swin_small_224"
MODEL_NAME = "swin_small_patch4_window7_224.ms_in22k_ft_in1k"
FALLBACK_MODEL_NAMES = [
    "swin_small_patch4_window7_224",
    "convnext_small.fb_in22k_ft_in1k",
]

SEED = 42
N_FOLDS = 5
NUM_CLASSES = 8
IMG_SIZE = 224

BATCH_SIZE = 64
EVAL_BATCH_SIZE = 128
EPOCHS = 22
WARMUP_EPOCHS = 2
COOLDOWN_EPOCHS = 4  # Disable Mixup in final 4 epochs for crisp calibration
LR = 1.2e-4
MIN_LR = 1e-6
WEIGHT_DECAY = 0.05
LABEL_SMOOTHING = 0.05
DROP_PATH_RATE = 0.15
MIXUP_ALPHA = 0.2
MIXUP_PROB = 0.4
EMA_DECAY = 0.994
GRAD_CLIP_NORM = 1.0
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
            print(f"Resolved Kaggle data_dir: {data_dir}", flush=True)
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
        overlap = set(groups[tr_idx]).intersection(set(groups[va_idx]))
        assert len(overlap) == 0, f"Group leakage detected in fold {fold}: {len(overlap)} overlapping hashes!"
    assert (folds >= 0).all(), "Unassigned samples in CV split!"
    return folds, groups


def build_and_verify_submission(
    test_scores_raw_order: np.ndarray,
    test_ids: np.ndarray,
    sample_sub: pd.DataFrame,
    y_train: np.ndarray,
    save_path: Path,
):
    """Align test predictions to sorted id order (0..5127), verify all competition rules, and save CSV."""
    sort_idx = np.argsort(test_ids)
    sorted_ids = test_ids[sort_idx]
    sorted_scores = test_scores_raw_order[sort_idx]
    sorted_preds = sorted_scores.argmax(axis=1).astype(np.int64)

    sub = pd.DataFrame({"id": sorted_ids, "label": sorted_preds})

    assert list(sub.columns) == ["id", "label"], f"Invalid columns: {list(sub.columns)}"
    assert len(sub) == 5128, f"Expected 5128 rows, got {len(sub)}"
    assert sub.isnull().sum().sum() == 0, "NaNs found in submission!"
    assert np.array_equal(sub["id"].values, sample_sub["id"].values), "ID mismatch with sample_submission.csv!"
    assert set(sub["label"].unique()).issubset(set(range(NUM_CLASSES))), "Labels outside 0..7!"

    sub.to_csv(save_path, index=False)

    print("\n=== SUBMISSION DISTRIBUTION CHECK ===")
    print(f"{'Class':<24} {'Train %':>9} {'Pred %':>9} {'Pred Count':>11}")
    for c in range(NUM_CLASSES):
        tr_pct = 100.0 * (y_train == c).mean()
        pr_cnt = int((sorted_preds == c).sum())
        pr_pct = 100.0 * pr_cnt / len(sorted_preds)
        print(f"{c}: {CLASS_NAMES[c]:<21} {tr_pct:8.2f}% {pr_pct:8.2f}% {pr_cnt:11d}")

    return sub, sorted_scores, sort_idx


def run_local_sanity_check():
    """Fast CPU-only sanity check verifying data, CV split, duplicate isolation, and ID alignment."""
    print(f"=== RUNNING LOCAL CPU SANITY CHECK ({EXP_NAME}) ===")
    seed_everything(SEED)
    data_dir, out_dir = resolve_paths()
    X_train, y_train, train_ids, X_test, test_ids, sample_sub = load_competition_data(data_dir)
    folds, groups = make_cv_folds(X_train, y_train, N_FOLDS, SEED)

    fold_hash = hashlib.md5(folds.tobytes()).hexdigest()
    print(f"Loaded X_train={X_train.shape}, X_test={X_test.shape}, unique_groups={len(np.unique(groups))}")
    print(f"CV folds MD5 (must match Stage 1): {fold_hash}")
    for f in range(N_FOLDS):
        va_mask = folds == f
        counts = np.bincount(y_train[va_mask], minlength=NUM_CLASSES)
        print(f"  Fold {f}: n_val={va_mask.sum():4d} | class_counts={counts.tolist()}")

    rng = np.random.default_rng(SEED)
    dummy_probs = rng.dirichlet(np.bincount(y_train) / 100.0, size=len(X_test)).astype(np.float32)
    dummy_path = out_dir / "sanity_submission.csv"
    sub, sorted_probs, _ = build_and_verify_submission(dummy_probs, test_ids, sample_sub, y_train, dummy_path)
    assert sorted_probs.shape == (5128, NUM_CLASSES)
    print(f"\nSanity check PASSED! Dummy submission verified at {dummy_path}")


# =============================================================================
# Deep Learning Pipeline (True 2-GPU Parallel-Fold Execution on Kaggle T4 x2)
# =============================================================================
def run_training():
    import timm
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    seed_everything(SEED)
    has_cuda = torch.cuda.is_available()
    n_gpus = torch.cuda.device_count() if has_cuda else 0
    print(f"=== {EXP_NAME} | CUDA: {has_cuda} | GPUs: {n_gpus} | Mode: Parallel-Fold ===", flush=True)
    if has_cuda:
        for g in range(n_gpus):
            print(f"  GPU[{g}]: {torch.cuda.get_device_name(g)}", flush=True)
        print(f"  PyTorch: {torch.__version__} | timm: {timm.__version__}", flush=True)

    data_dir, out_dir = resolve_paths()
    X_train, y_train, train_ids, X_test, test_ids, sample_sub = load_competition_data(data_dir)
    folds, _ = make_cv_folds(X_train, y_train, N_FOLDS, SEED)

    # Pre-convert compact 28x28 tensors in RAM once (~160 MB total) -> zero DataLoader overhead
    X_train_t = torch.from_numpy(np.ascontiguousarray(X_train)).permute(0, 3, 1, 2).float().div_(255.0)
    y_train_t = torch.from_numpy(np.ascontiguousarray(y_train)).long()
    X_test_t = torch.from_numpy(np.ascontiguousarray(X_test)).permute(0, 3, 1, 2).float().div_(255.0)

    # Pre-download & cache pretrained weights once on main thread (avoids race across threads)
    resolved_model_name = None
    norm_mean = IMAGENET_MEAN
    norm_std = IMAGENET_STD
    last_err = None
    for candidate in [MODEL_NAME] + FALLBACK_MODEL_NAMES:
        try:
            probe = timm.create_model(
                candidate, pretrained=True, num_classes=NUM_CLASSES, drop_path_rate=DROP_PATH_RATE
            )
            data_cfg = timm.data.resolve_model_data_config(probe)
            norm_mean = tuple(float(v) for v in data_cfg.get("mean", IMAGENET_MEAN))
            norm_std = tuple(float(v) for v in data_cfg.get("std", IMAGENET_STD))
            resolved_model_name = candidate
            del probe
            break
        except Exception as e:
            last_err = e
            print(f"Warning: failed to load {candidate} ({e})", flush=True)
    if resolved_model_name is None:
        raise RuntimeError(f"Could not load any candidate model: {last_err}")
    print(f"Resolved model: {resolved_model_name} | norm mean={norm_mean}, std={norm_std}", flush=True)

    print_lock = threading.Lock()
    model_load_lock = threading.Lock()
    accum_lock = threading.Lock()

    def log(msg: str):
        with print_lock:
            print(msg, flush=True)

    # Shared output arrays (OOF indices are disjoint per fold; test accumulation uses accum_lock)
    oof_probs_no_tta = np.zeros((len(X_train), NUM_CLASSES), dtype=np.float32)
    oof_probs_tta = np.zeros((len(X_train), NUM_CLASSES), dtype=np.float32)
    oof_logits_tta = np.zeros((len(X_train), NUM_CLASSES), dtype=np.float32)

    test_probs_no_tta = np.zeros((len(X_test), NUM_CLASSES), dtype=np.float32)
    test_probs_tta = np.zeros((len(X_test), NUM_CLASSES), dtype=np.float32)
    test_logits_tta = np.zeros((len(X_test), NUM_CLASSES), dtype=np.float32)

    fold_summaries = [None] * N_FOLDS
    thread_errors = []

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
            for ema_p, p in zip(self.ema.parameters(), model.parameters()):
                ema_p.mul_(d).add_(p.detach(), alpha=1.0 - d)
            for ema_b, b in zip(self.ema.buffers(), model.buffers()):
                ema_b.copy_(b)

    def build_optimizer(model: nn.Module):
        decay_params = []
        no_decay_params = []
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            if (
                param.ndim <= 1
                or name.endswith(".bias")
                or "relative_position_bias_table" in name
                or "pos_embed" in name
                or "cls_token" in name
            ):
                no_decay_params.append(param)
            else:
                decay_params.append(param)
        return torch.optim.AdamW(
            [
                {"params": decay_params, "weight_decay": WEIGHT_DECAY},
                {"params": no_decay_params, "weight_decay": 0.0},
            ],
            lr=LR,
        )

    def soft_target_ce(logits: torch.Tensor, soft_targets: torch.Tensor) -> torch.Tensor:
        log_probs = F.log_softmax(logits.float(), dim=1)
        return -(soft_targets * log_probs).sum(dim=1).mean()

    def train_single_fold(fold: int, gpu_id: int):
        dev = torch.device(f"cuda:{gpu_id}") if has_cuda else torch.device("cpu")
        ctx = torch.cuda.device(gpu_id) if has_cuda else _NullContext()

        with ctx:
            fold_t0 = time.time()
            np_rng = np.random.default_rng(SEED + fold)
            t_gen = torch.Generator(device=dev).manual_seed(SEED + fold)

            mean_t = torch.tensor(norm_mean, device=dev, dtype=torch.float32).view(1, 3, 1, 1)
            std_t = torch.tensor(norm_std, device=dev, dtype=torch.float32).view(1, 3, 1, 1)

            @torch.no_grad()
            def preprocess_eval(x: torch.Tensor) -> torch.Tensor:
                x = F.interpolate(x, size=(IMG_SIZE, IMG_SIZE), mode="bicubic", align_corners=False).clamp_(0.0, 1.0)
                return (x - mean_t) / std_t

            @torch.no_grad()
            def preprocess_train(x: torch.Tensor) -> torch.Tensor:
                x = F.interpolate(x, size=(IMG_SIZE, IMG_SIZE), mode="bicubic", align_corners=False).clamp_(0.0, 1.0)
                B = x.size(0)

                # 1. Exact lossless D4 symmetries
                hmask = (torch.rand(B, device=dev, generator=t_gen) < 0.5)[:, None, None, None]
                x = torch.where(hmask, torch.flip(x, dims=[3]), x)

                vmask = (torch.rand(B, device=dev, generator=t_gen) < 0.5)[:, None, None, None]
                x = torch.where(vmask, torch.flip(x, dims=[2]), x)

                k_vals = torch.randint(0, 4, (B,), device=dev, generator=t_gen)
                for k in (1, 2, 3):
                    kmask = (k_vals == k)[:, None, None, None]
                    if kmask.any():
                        x = torch.where(kmask, torch.rot90(x, k=k, dims=[2, 3]), x)

                # 2. Continuous rotation [-180, +180] + symmetric zoom [0.94, 1.06] + shift [+/-4%] with reflect padding
                apply_aff = torch.rand(B, device=dev, generator=t_gen) < 0.70
                if apply_aff.any():
                    angles = (torch.rand(B, device=dev, generator=t_gen) * 2.0 - 1.0) * math.pi
                    scales = torch.empty(B, device=dev).uniform_(0.94, 1.06, generator=t_gen)
                    inv_s = 1.0 / scales
                    tx = torch.empty(B, device=dev).uniform_(-0.08, 0.08, generator=t_gen)
                    ty = torch.empty(B, device=dev).uniform_(-0.08, 0.08, generator=t_gen)
                    cos_a = torch.cos(angles) * inv_s
                    sin_a = torch.sin(angles) * inv_s
                    theta = torch.stack([
                        torch.stack([cos_a, -sin_a, tx], dim=1),
                        torch.stack([sin_a, cos_a, ty], dim=1),
                    ], dim=1)
                    grid = F.affine_grid(theta, x.size(), align_corners=False)
                    x_aff = F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)
                    x = torch.where(apply_aff[:, None, None, None], x_aff, x)

                # 3. Conservative Giemsa stain-preserving color jitter (p=0.80)
                apply_col = (torch.rand(B, device=dev, generator=t_gen) < 0.80)[:, None, None, None]
                if apply_col.any():
                    xc = x
                    b_fac = torch.empty(B, 1, 1, 1, device=dev).uniform_(0.90, 1.10, generator=t_gen)
                    xc = xc * b_fac
                    c_fac = torch.empty(B, 1, 1, 1, device=dev).uniform_(0.90, 1.10, generator=t_gen)
                    c_mean = xc.mean(dim=(2, 3), keepdim=True)
                    xc = (xc - c_mean) * c_fac + c_mean
                    s_fac = torch.empty(B, 1, 1, 1, device=dev).uniform_(0.90, 1.10, generator=t_gen)
                    gray = 0.2989 * xc[:, 0:1] + 0.5870 * xc[:, 1:2] + 0.1140 * xc[:, 2:3]
                    xc = gray + (xc - gray) * s_fac
                    ch_gain = torch.empty(B, 3, 1, 1, device=dev).uniform_(0.97, 1.03, generator=t_gen)
                    xc = (xc * ch_gain).clamp_(0.0, 1.0)
                    x = torch.where(apply_col, xc, x)

                return (x - mean_t) / std_t

            @torch.no_grad()
            def evaluate_indices(model: nn.Module, indices: np.ndarray, criterion: nn.Module):
                model.eval()
                total_loss = 0.0
                correct = 0
                total = 0
                for start in range(0, len(indices), EVAL_BATCH_SIZE):
                    idx_b = indices[start : start + EVAL_BATCH_SIZE]
                    imgs = preprocess_eval(X_train_t[idx_b].to(dev, non_blocking=True))
                    tgts = y_train_t[idx_b].to(dev, non_blocking=True)
                    with torch.amp.autocast("cuda", enabled=has_cuda):
                        logits = model(imgs)
                    logits_f = logits.float()
                    loss = criterion(logits_f, tgts)
                    total_loss += loss.item() * tgts.size(0)
                    correct += (logits_f.argmax(dim=1) == tgts).sum().item()
                    total += tgts.size(0)
                return total_loss / total, correct / total

            @torch.no_grad()
            def predict_tensor(model: nn.Module, x_tensor: torch.Tensor, indices: np.ndarray, use_tta: bool = True):
                model.eval()
                all_probs = []
                all_logits = []
                for start in range(0, len(indices), EVAL_BATCH_SIZE):
                    idx_b = indices[start : start + EVAL_BATCH_SIZE]
                    imgs = preprocess_eval(x_tensor[idx_b].to(dev, non_blocking=True))
                    if not use_tta:
                        with torch.amp.autocast("cuda", enabled=has_cuda):
                            logits = model(imgs).float()
                        probs = F.softmax(logits, dim=1)
                        all_logits.append(logits.cpu().numpy())
                        all_probs.append(probs.cpu().numpy())
                    else:
                        tta_probs = None
                        tta_logits = None
                        for flip in (False, True):
                            x_f = torch.flip(imgs, dims=[3]) if flip else imgs
                            for k in range(4):
                                x_aug = torch.rot90(x_f, k=k, dims=[2, 3]) if k > 0 else x_f
                                with torch.amp.autocast("cuda", enabled=has_cuda):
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

            tr_idx = np.where(folds != fold)[0]
            va_idx = np.where(folds == fold)[0]
            n_steps_per_epoch = len(tr_idx) // BATCH_SIZE

            with model_load_lock:
                model = timm.create_model(
                    resolved_model_name,
                    pretrained=True,
                    num_classes=NUM_CLASSES,
                    drop_path_rate=DROP_PATH_RATE,
                ).to(dev)
            ema = ModelEMA(model, decay=EMA_DECAY)
            val_criterion = nn.CrossEntropyLoss()
            optimizer = build_optimizer(model)

            total_steps = EPOCHS * n_steps_per_epoch
            warmup_steps = WARMUP_EPOCHS * n_steps_per_epoch

            def lr_lambda(step):
                if step < warmup_steps:
                    return float(step + 1) / float(max(1, warmup_steps))
                progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
                cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
                return (MIN_LR / LR) + (1.0 - MIN_LR / LR) * cosine

            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
            scaler = torch.amp.GradScaler("cuda", enabled=has_cuda)

            best_val_acc = -1.0
            best_val_loss = float("inf")
            best_epoch = -1
            best_train_acc = 0.0
            best_source = "ema"
            best_state = None

            tag = f"[F{fold + 1}/GPU{gpu_id}]"
            log(f"\n========== {tag} Start (train={len(tr_idx)}, val={len(va_idx)}) ==========")

            for epoch in range(1, EPOCHS + 1):
                ep_t0 = time.time()
                model.train()
                tr_loss_sum = 0.0
                tr_correct = 0
                tr_total = 0
                use_mixup_epoch = epoch <= (EPOCHS - COOLDOWN_EPOCHS)

                perm_all = np_rng.permutation(len(tr_idx))
                for step in range(n_steps_per_epoch):
                    b_sel = tr_idx[perm_all[step * BATCH_SIZE : (step + 1) * BATCH_SIZE]]
                    images = preprocess_train(X_train_t[b_sel].to(dev, non_blocking=True))
                    targets = y_train_t[b_sel].to(dev, non_blocking=True)
                    B = targets.size(0)

                    smooth_targets = torch.full((B, NUM_CLASSES), LABEL_SMOOTHING / NUM_CLASSES, device=dev)
                    smooth_targets.scatter_(
                        1, targets.unsqueeze(1), 1.0 - LABEL_SMOOTHING + LABEL_SMOOTHING / NUM_CLASSES
                    )

                    if use_mixup_epoch and MIXUP_PROB > 0.0 and float(np_rng.random()) < MIXUP_PROB:
                        lam = float(np_rng.beta(MIXUP_ALPHA, MIXUP_ALPHA))
                        m_perm = torch.randperm(B, device=dev, generator=t_gen)
                        images = lam * images + (1.0 - lam) * images[m_perm]
                        batch_targets = lam * smooth_targets + (1.0 - lam) * smooth_targets[m_perm]
                    else:
                        batch_targets = smooth_targets

                    optimizer.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", enabled=has_cuda):
                        logits = model(images)
                    loss = soft_target_ce(logits, batch_targets)

                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
                    scaler.step(optimizer)
                    scaler.update()
                    scheduler.step()
                    ema.update(model)

                    tr_loss_sum += loss.item() * B
                    tr_correct += (logits.detach().argmax(dim=1) == batch_targets.argmax(dim=1)).sum().item()
                    tr_total += B

                tr_loss = tr_loss_sum / tr_total
                tr_acc = tr_correct / tr_total

                # Evaluate EMA every epoch; check raw too during final cooldown epochs
                va_loss_ema, va_acc_ema = evaluate_indices(ema.ema, va_idx, val_criterion)
                ep_acc, ep_loss, ep_src, ep_model = va_acc_ema, va_loss_ema, "ema", ema.ema
                raw_str = ""
                if epoch > (EPOCHS - COOLDOWN_EPOCHS):
                    va_loss_raw, va_acc_raw = evaluate_indices(model, va_idx, val_criterion)
                    raw_str = f" va_raw={va_acc_raw:.4f}"
                    if (va_acc_raw > va_acc_ema) or (va_acc_raw == va_acc_ema and va_loss_raw < va_loss_ema):
                        ep_acc, ep_loss, ep_src, ep_model = va_acc_raw, va_loss_raw, "raw", model

                gap = tr_acc - ep_acc
                improved = False
                if epoch > WARMUP_EPOCHS:
                    improved = (ep_acc > best_val_acc) or (ep_acc == best_val_acc and ep_loss < best_val_loss)
                    if improved:
                        best_val_acc = ep_acc
                        best_val_loss = ep_loss
                        best_epoch = epoch
                        best_train_acc = tr_acc
                        best_source = ep_src
                        best_state = {k: v.detach().cpu().clone() for k, v in ep_model.state_dict().items()}

                ep_dt = time.time() - ep_t0
                if epoch in (1, 2, 3, 5, 8, 10, 12, 15, 18, 20, EPOCHS) or improved:
                    mark = f" *({ep_src})" if improved else ""
                    log(
                        f"{tag} Ep {epoch:02d}/{EPOCHS} ({ep_dt:.1f}s) | "
                        f"tr_loss={tr_loss:.4f} tr_acc={tr_acc:.4f} | "
                        f"va_ema={va_acc_ema:.4f}{raw_str} va_loss={ep_loss:.4f} | "
                        f"gap={gap:+.4f}{mark}"
                    )

            # Predict OOF + Test with best weights
            ema.ema.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
            va_probs_no_tta, _ = predict_tensor(ema.ema, X_train_t, va_idx, use_tta=False)
            va_probs_tta, va_logits_tta = predict_tensor(ema.ema, X_train_t, va_idx, use_tta=USE_TTA)

            oof_probs_no_tta[va_idx] = va_probs_no_tta
            oof_probs_tta[va_idx] = va_probs_tta
            oof_logits_tta[va_idx] = va_logits_tta

            fold_acc_no_tta = accuracy_score(y_train[va_idx], va_probs_no_tta.argmax(axis=1))
            fold_acc_tta = accuracy_score(y_train[va_idx], va_probs_tta.argmax(axis=1))
            fold_acc_logits = accuracy_score(y_train[va_idx], va_logits_tta.argmax(axis=1))

            all_test_idx = np.arange(len(X_test))
            te_probs_no_tta_fold, _ = predict_tensor(ema.ema, X_test_t, all_test_idx, use_tta=False)
            te_probs_fold, te_logits_fold = predict_tensor(ema.ema, X_test_t, all_test_idx, use_tta=USE_TTA)

            with accum_lock:
                test_probs_no_tta[:] += te_probs_no_tta_fold / N_FOLDS
                test_probs_tta[:] += te_probs_fold / N_FOLDS
                test_logits_tta[:] += te_logits_fold / N_FOLDS

            elapsed = time.time() - fold_t0
            log(
                f"--> {tag} DONE | Best Ep={best_epoch:02d} ({best_source}) | "
                f"No-TTA={fold_acc_no_tta:.5f} | 8x-TTA(prob)={fold_acc_tta:.5f} | "
                f"8x-TTA(logit)={fold_acc_logits:.5f} | Time={elapsed / 60.0:.1f}m"
            )
            fold_summaries[fold] = {
                "fold": fold,
                "gpu_id": gpu_id,
                "best_epoch": best_epoch,
                "best_source": best_source,
                "best_train_acc": float(best_train_acc),
                "val_acc_no_tta": float(fold_acc_no_tta),
                "val_acc_tta": float(fold_acc_tta),
                "val_acc_tta_logits": float(fold_acc_logits),
                "val_loss": float(best_val_loss),
                "train_val_gap": float(best_train_acc - fold_acc_no_tta),
                "elapsed_sec": float(elapsed),
            }

            del model, ema, optimizer, scheduler, best_state
            if has_cuda:
                torch.cuda.empty_cache()

    class _NullContext:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def gpu_worker(gpu_id: int, fold_list):
        try:
            for f in fold_list:
                train_single_fold(f, gpu_id)
        except Exception as e:
            import traceback

            traceback.print_exc()
            thread_errors.append((gpu_id, e))

    start_time = time.time()
    if n_gpus >= 2:
        log("Launching 2-GPU Parallel-Fold Execution: GPU0 -> Folds [1,2,3] | GPU1 -> Folds [4,5]")
        t0 = threading.Thread(target=gpu_worker, args=(0, [0, 1, 2]))
        t1 = threading.Thread(target=gpu_worker, args=(1, [3, 4]))
        t0.start()
        t1.start()
        t0.join()
        t1.join()
    else:
        gpu_worker(0, list(range(N_FOLDS)))

    if thread_errors:
        raise RuntimeError(f"Training failed in worker thread(s): {thread_errors}")

    # -------------------------------------------------------------------------
    # Full OOF Evaluation & Save All Artifacts
    # -------------------------------------------------------------------------
    oof_acc_no_tta = accuracy_score(y_train, oof_probs_no_tta.argmax(axis=1))
    oof_acc_tta = accuracy_score(y_train, oof_probs_tta.argmax(axis=1))
    oof_acc_logits = accuracy_score(y_train, oof_logits_tta.argmax(axis=1))

    candidates = [
        ("8x_tta_probs", oof_acc_tta, oof_probs_tta, test_probs_tta),
        ("8x_tta_logits", oof_acc_logits, oof_logits_tta, test_logits_tta),
        ("no_tta_probs", oof_acc_no_tta, oof_probs_no_tta, test_probs_no_tta),
    ]
    best_mode, best_oof_acc, best_oof_scores, best_test_scores = max(candidates, key=lambda item: item[1])
    oof_preds = best_oof_scores.argmax(axis=1)

    total_time = time.time() - start_time
    print("\n" + "=" * 72)
    print(f"FINAL OOF ACCURACY ({EXP_NAME}):")
    print(f"  OOF Accuracy (No TTA):        {oof_acc_no_tta:.5f} ({int((oof_probs_no_tta.argmax(1) == y_train).sum())}/{len(y_train)})")
    print(f"  OOF Accuracy (8x TTA probs):  {oof_acc_tta:.5f} ({int((oof_probs_tta.argmax(1) == y_train).sum())}/{len(y_train)})")
    print(f"  OOF Accuracy (8x TTA logits): {oof_acc_logits:.5f} ({int((oof_logits_tta.argmax(1) == y_train).sum())}/{len(y_train)})")
    print(f"  Selected for submission.csv:  {best_mode} ({best_oof_acc:.5f})")
    print(f"  Total Wall-Clock Runtime:     {total_time / 60.0:.2f} min")
    print("=" * 72)

    print(f"\n=== PER-CLASS CLASSIFICATION REPORT ({best_mode}) ===")
    print(classification_report(y_train, oof_preds, target_names=CLASS_NAMES, digits=4))

    cm = confusion_matrix(y_train, oof_preds)
    print("=== CONFUSION MATRIX (Rows=True, Cols=Pred) ===")
    print(cm)

    sub_path = out_dir / "submission.csv"
    _, _, sort_idx = build_and_verify_submission(
        best_test_scores, test_ids, sample_sub, y_train, sub_path
    )

    np.save(out_dir / f"oof_probs_{EXP_NAME}.npy", oof_probs_tta.astype(np.float32))
    np.save(out_dir / f"oof_logits_{EXP_NAME}.npy", oof_logits_tta.astype(np.float32))
    np.save(out_dir / f"oof_probs_notta_{EXP_NAME}.npy", oof_probs_no_tta.astype(np.float32))
    np.save(out_dir / f"test_probs_{EXP_NAME}.npy", test_probs_tta[sort_idx].astype(np.float32))
    np.save(out_dir / f"test_logits_{EXP_NAME}.npy", test_logits_tta[sort_idx].astype(np.float32))
    np.save(out_dir / f"test_probs_notta_{EXP_NAME}.npy", test_probs_no_tta[sort_idx].astype(np.float32))

    metrics = {
        "exp_name": EXP_NAME,
        "model_name": resolved_model_name,
        "img_size": IMG_SIZE,
        "epochs": EPOCHS,
        "warmup_epochs": WARMUP_EPOCHS,
        "cooldown_epochs": COOLDOWN_EPOCHS,
        "batch_size": BATCH_SIZE,
        "lr": LR,
        "weight_decay": WEIGHT_DECAY,
        "label_smoothing": LABEL_SMOOTHING,
        "mixup_alpha": MIXUP_ALPHA,
        "mixup_prob": MIXUP_PROB,
        "ema_decay": EMA_DECAY,
        "oof_acc_no_tta": float(oof_acc_no_tta),
        "oof_acc_tta": float(oof_acc_tta),
        "oof_acc_tta_logits": float(oof_acc_logits),
        "selected_submission_mode": best_mode,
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
