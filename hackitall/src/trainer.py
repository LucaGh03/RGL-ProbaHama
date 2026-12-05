"""Engine comun de antrenare pentru BloodMNIST (PyTorch + timm + D4 TTA + EMA + MixUp)."""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any

import albumentations as A
import cv2
import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
from albumentations.pytorch import ToTensorV2
from sklearn.metrics import accuracy_score
from timm.data import Mixup, resolve_model_data_config
from timm.loss import SoftTargetCrossEntropy
from timm.utils import ModelEmaV2
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from src.utils import (
    PROJECT_ROOT,
    d4_tta_predict,
    evaluate_and_report,
    find_data_dir,
    load_npz_data,
    log_experiment,
    save_and_validate_submission,
    seed_everything,
)


class BloodMNISTDataset(Dataset):
    """Dataset rapid direct din RAM (numpy uint8)."""

    def __init__(self, images: np.ndarray, labels: np.ndarray | None = None, transform: A.Compose | None = None):
        self.images = images
        self.labels = labels
        self.transform = transform

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> Any:
        img = self.images[idx]
        if self.transform is not None:
            img = self.transform(image=img)["image"]
        if self.labels is not None:
            return img, int(self.labels[idx])
        return img


def get_transforms(
    img_size: int,
    mean: tuple[float, ...],
    std: tuple[float, ...],
    is_train: bool = True,
) -> A.Compose:
    """Construiește augmentările specifice celulelor sanguine (invarianță D4, fără hue shift agresiv)."""
    ops: list[Any] = []
    if img_size != 28:
        ops.append(A.Resize(height=img_size, width=img_size, interpolation=cv2.INTER_CUBIC))

    if is_train:
        ops.extend(
            [
                A.RandomRotate90(p=0.5),
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.Rotate(limit=45, border_mode=cv2.BORDER_REFLECT_101, p=0.5),
                A.RandomBrightnessContrast(brightness_limit=0.1, contrast_limit=0.1, p=0.5),
            ]
        )

    ops.extend([A.Normalize(mean=mean, std=std), ToTensorV2()])
    return A.Compose(ops)


def build_model(
    model_name: str,
    num_classes: int = 8,
    pretrained: bool = True,
    drop_path_rate: float = 0.1,
) -> tuple[nn.Module, tuple[float, ...], tuple[float, ...]]:
    """Creează modelul din timm sau o variantă CIFAR-style pentru rezoluții mici (28x28 / 64x64)."""
    cifar_resnet_map = {
        "cifar_resnet18": "resnet18",
        "cifar_resnet34": "resnet34",
        "cifar_resnet50": "resnet50",
    }

    if model_name in cifar_resnet_map:
        base_name = cifar_resnet_map[model_name]
        model = timm.create_model(base_name, pretrained=pretrained, num_classes=num_classes)
        model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        model.maxpool = nn.Identity()
    elif model_name == "cifar_densenet121":
        model = timm.create_model("densenet121", pretrained=pretrained, num_classes=num_classes)
        model.features.conv0 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        model.features.pool0 = nn.Identity()
    else:
        try:
            model = timm.create_model(
                model_name,
                pretrained=pretrained,
                num_classes=num_classes,
                drop_path_rate=drop_path_rate,
            )
        except TypeError:
            model = timm.create_model(model_name, pretrained=pretrained, num_classes=num_classes)

    data_cfg = resolve_model_data_config(model)
    mean = tuple(float(x) for x in data_cfg.get("mean", (0.485, 0.456, 0.406)))
    std = tuple(float(x) for x in data_cfg.get("std", (0.229, 0.224, 0.225)))
    return model, mean, std


def get_param_groups(
    model: nn.Module,
    lr: float,
    backbone_lr_mult: float = 0.2,
    weight_decay: float = 1e-2,
) -> list[dict[str, Any]]:
    """Separă learning rate-ul între backbone și head, fără weight decay pe bias/Norm."""
    head_keywords = ("head", "fc", "classifier")
    groups: dict[tuple[float, float], list[torch.nn.Parameter]] = {}

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        is_head = any(k in name.split(".") for k in head_keywords) or any(
            name.startswith(k) for k in head_keywords
        )
        param_lr = lr if is_head else lr * backbone_lr_mult
        param_wd = 0.0 if (param.ndim <= 1 or name.endswith(".bias")) else weight_decay
        key = (param_lr, param_wd)
        groups.setdefault(key, []).append(param)

    return [
        {"params": params, "lr": param_lr, "weight_decay": param_wd}
        for (param_lr, param_wd), params in groups.items()
    ]


@torch.no_grad()
def _eval_fast(model: nn.Module, loader: DataLoader, device: torch.device, use_amp: bool) -> float:
    """Evaluare rapidă fără TTA la finalul fiecărei epoci."""
    model.eval()
    amp_enabled = use_amp and device.type == "cuda"
    preds_all: list[np.ndarray] = []
    targets_all: list[np.ndarray] = []

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
            logits = model(images)
        preds_all.append(logits.argmax(dim=1).cpu().numpy())
        targets_all.append(targets.numpy())

    return float(accuracy_score(np.concatenate(targets_all), np.concatenate(preds_all)))


def _build_scheduler(optimizer: torch.optim.Optimizer, total_steps: int, warmup_steps: int) -> torch.optim.lr_scheduler.LambdaLR:
    """Linear warmup urmat de Cosine Annealing."""

    def lr_lambda(step: int) -> float:
        if total_steps <= 0:
            return 1.0
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        progress = min(max(progress, 0.0), 1.0)
        return max(1e-3, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def run_training(cfg: dict[str, Any]) -> None:
    """Rulează antrenarea pe fold-urile cerute, salvează OOF/Test cu D4 TTA și validează submisia."""
    seed = int(cfg.get("seed", 42))
    seed_everything(seed)

    exp_name: str = cfg["exp_name"]
    model_name: str = cfg["model_name"]
    img_size: int = int(cfg.get("img_size", 224))
    batch_size: int = int(cfg.get("batch_size", 64))
    epochs: int = int(cfg.get("epochs", 15))
    warmup_epochs: int = int(cfg.get("warmup_epochs", 2))
    clean_epochs: int = int(cfg.get("clean_epochs", 3))
    lr: float = float(cfg.get("lr", 5e-4))
    backbone_lr_mult: float = float(cfg.get("backbone_lr_mult", 0.2))
    weight_decay: float = float(cfg.get("weight_decay", 1e-2))
    label_smoothing: float = float(cfg.get("label_smoothing", 0.05))
    drop_path_rate: float = float(cfg.get("drop_path_rate", 0.1))
    use_mixup: bool = bool(cfg.get("use_mixup", True))
    mixup_alpha: float = float(cfg.get("mixup_alpha", 0.2))
    cutmix_alpha: float = float(cfg.get("cutmix_alpha", 0.2))
    mixup_prob: float = float(cfg.get("mixup_prob", 0.5))
    use_ema: bool = bool(cfg.get("use_ema", True))
    ema_decay: float = float(cfg.get("ema_decay", 0.995))
    use_tta: bool = bool(cfg.get("use_tta", True))
    use_amp: bool = bool(cfg.get("use_amp", True))
    folds_to_run: list[int] = list(cfg.get("folds", [0]))
    pretrained: bool = bool(cfg.get("pretrained", True))

    default_workers = 0 if os.name == "nt" else 2
    num_workers = int(cfg.get("num_workers", default_workers))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Experiment: {exp_name} | Model: {model_name} | Img: {img_size} | Device: {device}")

    data_dir = find_data_dir(cfg.get("data_dir"))
    X_train, y_train, _, X_test, test_ids = load_npz_data(data_dir)

    folds_path = PROJECT_ROOT / "data" / "folds.csv"
    if not folds_path.exists():
        raise FileNotFoundError(
            f"Nu am găsit {folds_path}!\n"
            "Omul 1 trebuie să ruleze mai întâi: python src/00_eda_folds.py"
        )
    folds_df = pd.read_csv(folds_path)
    if len(folds_df) != len(X_train):
        raise ValueError(f"folds.csv are {len(folds_df)} rânduri, dar train.npz are {len(X_train)} imagini!")

    fold_array = folds_df["fold"].to_numpy()
    num_classes = 8

    # Obținem mean/std pentru model
    tmp_model, mean, std = build_model(model_name, num_classes=num_classes, pretrained=False, drop_path_rate=drop_path_rate)
    del tmp_model

    train_tf = get_transforms(img_size, mean, std, is_train=True)
    eval_tf = get_transforms(img_size, mean, std, is_train=False)

    test_ds = BloodMNISTDataset(X_test, labels=None, transform=eval_tf)
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size * 2,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )

    ckpt_dir = PROJECT_ROOT / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    oof_logits = np.zeros((len(X_train), num_classes), dtype=np.float32)
    oof_filled = np.zeros(len(X_train), dtype=bool)
    test_logits_folds: list[np.ndarray] = []

    for fold in folds_to_run:
        print(f"\n--- Antrenare Fold {fold} ({exp_name}) ---")
        seed_everything(seed + fold)

        tr_idx = np.where(fold_array != fold)[0]
        va_idx = np.where(fold_array == fold)[0]

        tr_ds = BloodMNISTDataset(X_train[tr_idx], y_train[tr_idx], transform=train_tf)
        va_ds = BloodMNISTDataset(X_train[va_idx], y_train[va_idx], transform=eval_tf)

        drop_last = use_mixup and len(tr_ds) > batch_size
        tr_loader = DataLoader(
            tr_ds,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=(device.type == "cuda"),
            drop_last=drop_last,
        )
        va_loader = DataLoader(
            va_ds,
            batch_size=batch_size * 2,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=(device.type == "cuda"),
        )

        model, _, _ = build_model(
            model_name,
            num_classes=num_classes,
            pretrained=pretrained,
            drop_path_rate=drop_path_rate,
        )
        model.to(device)

        ema = ModelEmaV2(model, decay=ema_decay, device=device) if use_ema else None
        param_groups = get_param_groups(model, lr=lr, backbone_lr_mult=backbone_lr_mult, weight_decay=weight_decay)
        optimizer = torch.optim.AdamW(param_groups)

        steps_per_epoch = max(1, len(tr_loader))
        scheduler = _build_scheduler(
            optimizer,
            total_steps=epochs * steps_per_epoch,
            warmup_steps=warmup_epochs * steps_per_epoch,
        )
        scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and device.type == "cuda"))

        mixup_fn = (
            Mixup(
                mixup_alpha=mixup_alpha,
                cutmix_alpha=cutmix_alpha,
                prob=mixup_prob,
                switch_prob=0.5,
                mode="batch",
                label_smoothing=label_smoothing,
                num_classes=num_classes,
            )
            if use_mixup
            else None
        )
        soft_ce = SoftTargetCrossEntropy()
        hard_ce = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

        best_acc = -1.0
        best_path = ckpt_dir / f"{exp_name}_fold{fold}.pt"

        for epoch in range(epochs):
            model.train()
            active_mixup = mixup_fn is not None and (epoch < max(1, epochs - clean_epochs))
            running_loss = 0.0
            n_batches = 0

            pbar = tqdm(tr_loader, desc=f"Fold {fold} Ep {epoch + 1:02d}/{epochs}", leave=False)
            for images, targets in pbar:
                images = images.to(device, non_blocking=True)
                targets = targets.to(device, non_blocking=True)

                if active_mixup and len(images) % 2 == 0:
                    images, soft_targets = mixup_fn(images, targets)
                    loss_fn = soft_ce
                    target_for_loss = soft_targets
                else:
                    loss_fn = hard_ce
                    target_for_loss = targets

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=device.type, enabled=(use_amp and device.type == "cuda")):
                    outputs = model(images)
                    loss = loss_fn(outputs, target_for_loss)

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()

                if ema is not None:
                    ema.update(model)

                running_loss += float(loss.item())
                n_batches += 1
                pbar.set_postfix(loss=f"{running_loss / n_batches:.4f}")

            val_acc_raw = _eval_fast(model, va_loader, device, use_amp=use_amp)
            val_acc_ema = _eval_fast(ema.module, va_loader, device, use_amp=use_amp) if ema is not None else -1.0

            if val_acc_ema >= val_acc_raw and ema is not None:
                epoch_acc = val_acc_ema
                best_state = ema.module.state_dict()
                tag = "EMA"
            else:
                epoch_acc = val_acc_raw
                best_state = model.state_dict()
                tag = "RAW"

            improved = ""
            if epoch_acc > best_acc:
                best_acc = epoch_acc
                torch.save(best_state, best_path)
                improved = " *BEST*"

            print(
                f"  Ep {epoch + 1:02d}/{epochs} | loss={running_loss / max(1, n_batches):.4f} "
                f"| val_raw={val_acc_raw:.4f}"
                + (f" | val_ema={val_acc_ema:.4f}" if ema is not None else "")
                + f" ({tag}){improved}"
            )

        # Încărcăm cel mai bun checkpoint și rulăm D4 TTA (8x) pe Val și Test
        model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
        val_tta_logits = d4_tta_predict(model, va_loader, device, use_amp=use_amp, use_tta=use_tta)
        fold_tta_acc = float(accuracy_score(y_train[va_idx], np.argmax(val_tta_logits, axis=1)))
        print(f"-> Fold {fold} D4-TTA Accuracy: {fold_tta_acc:.4f} (fără TTA era {best_acc:.4f})")

        oof_logits[va_idx] = val_tta_logits
        oof_filled[va_idx] = True

        test_tta_logits = d4_tta_predict(model, test_loader, device, use_amp=use_amp, use_tta=use_tta)
        test_logits_folds.append(test_tta_logits)

        if device.type == "cuda":
            torch.cuda.empty_cache()

    eval_idx = np.where(oof_filled)[0]
    oof_acc = evaluate_and_report(
        y_train[eval_idx],
        oof_logits[eval_idx],
        title=f"{exp_name} (folds={folds_to_run})",
    )

    test_logits_mean = np.mean(test_logits_folds, axis=0).astype(np.float32)

    if set(folds_to_run) == {0, 1, 2, 3, 4}:
        preds_dir = PROJECT_ROOT / "preds"
        preds_dir.mkdir(parents=True, exist_ok=True)
        oof_path = preds_dir / f"oof_{exp_name}.npy"
        test_path = preds_dir / f"test_{exp_name}.npy"
        np.save(oof_path, oof_logits)
        np.save(test_path, test_logits_mean)
        print(f"\n[SALVAT] OOF -> {oof_path}")
        print(f"[SALVAT] Test -> {test_path}")

        sample_sub = data_dir / "sample_submission.csv"
        sub_path = PROJECT_ROOT / "submissions" / f"sub_{exp_name}.csv"
        save_and_validate_submission(
            test_ids=test_ids,
            test_logits=test_logits_mean,
            out_path=sub_path,
            sample_sub_path=sample_sub if sample_sub.exists() else None,
        )
        log_experiment(
            exp_name=exp_name,
            model_name=model_name,
            img_size=img_size,
            folds_run=folds_to_run,
            oof_acc=oof_acc,
            notes=f"tta={use_tta}, mixup={use_mixup}, ema={use_ema}",
        )
        print("\nUrmătorul pas: urcă preds/*.npy pe GitHub (git pull -> git add . -> git commit -> git push).")
    else:
        dev_dir = PROJECT_ROOT / "preds_dev"
        dev_dir.mkdir(parents=True, exist_ok=True)
        np.save(dev_dir / f"oof_{exp_name}_partial.npy", oof_logits[eval_idx])
        print(
            f"\n[INFO] Ai rulat doar fold-urile {folds_to_run} (test rapid). "
            "Dacă scorul e bun, schimbă 'folds': [0, 1, 2, 3, 4] și rulează din nou!"
        )
