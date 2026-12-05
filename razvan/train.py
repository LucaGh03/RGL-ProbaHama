import argparse
import os
import random
import time

import numpy as np
import pandas as pd
import timm
from timm.utils import ModelEmaV2
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

try:
    from tqdm.auto import tqdm
except ImportError:  # pragma: no cover
    def tqdm(iterable, **kwargs):
        return iterable

import config
from dataset import BloodMNISTDataset, predict_with_tta


def seed_everything(seed: int) -> None:
    """Set deterministic seeds for Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="5-Fold BloodMNIST Training")
    parser.add_argument("--model_name", type=str, default=config.MODEL_NAME)
    parser.add_argument("--img_size", type=int, default=config.IMG_SIZE)
    parser.add_argument("--epochs", type=int, default=config.EPOCHS)
    parser.add_argument("--batch_size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=config.LR)
    parser.add_argument("--warmup_epochs", type=int, default=2)
    parser.add_argument("--drop_path", type=float, default=0.15)
    parser.add_argument("--ema_decay", type=float, default=0.995)
    return parser.parse_args()


def evaluate_single_view(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
) -> float:
    """Compute single-view top-1 validation accuracy."""
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device, non_blocking=use_amp)
            labels = labels.to(device, non_blocking=use_amp)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(images)
            preds = logits.argmax(dim=-1)
            correct += int((preds == labels).sum().item())
            total += labels.size(0)
    return correct / max(total, 1)


def main() -> None:
    args = parse_args()
    os.makedirs(config.OUT_DIR, exist_ok=True)
    safe_name = args.model_name.replace("/", "_")

    with np.load(os.path.join(config.DATA_DIR, "train.npz")) as tr:
        train_images = tr["images"]
        train_labels = np.asarray(tr["labels"]).reshape(-1).astype(np.int64)
        train_ids = np.asarray(tr["ids"]).reshape(-1)

    with np.load(os.path.join(config.DATA_DIR, "test.npz")) as te:
        test_images = te["images"]
        test_ids = np.asarray(te["ids"]).reshape(-1)

    folds_df = pd.read_csv(os.path.join(config.OUT_DIR, "folds.csv"))
    if not np.array_equal(folds_df["id"].values, train_ids):
        raise ValueError("outputs/folds.csv IDs do not align with data/train.npz IDs.")
    folds = folds_df["fold"].values.astype(np.int64)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    oof_probs = np.zeros((len(train_images), config.NUM_CLASSES), dtype=np.float32)
    test_probs = np.zeros((len(test_images), config.NUM_CLASSES), dtype=np.float32)

    test_ds = BloodMNISTDataset(test_images, labels=None, img_size=args.img_size, is_train=False)
    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=use_amp,
        persistent_workers=True,
    )

    for fold in range(config.NUM_FOLDS):
        print(f"\n========== Fold {fold}/{config.NUM_FOLDS - 1} ({args.model_name}) ==========")
        seed_everything(config.SEED + fold)

        val_mask = folds == fold
        train_idx = np.where(~val_mask)[0]
        val_idx = np.where(val_mask)[0]

        train_ds = BloodMNISTDataset(
            train_images[train_idx],
            train_labels[train_idx],
            img_size=args.img_size,
            is_train=True,
        )
        val_ds = BloodMNISTDataset(
            train_images[val_idx],
            train_labels[val_idx],
            img_size=args.img_size,
            is_train=False,
        )

        train_loader = DataLoader(
            train_ds,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=4,
            pin_memory=use_amp,
            persistent_workers=True,
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=4,
            pin_memory=use_amp,
            persistent_workers=True,
        )

        try:
            model = timm.create_model(
                args.model_name,
                pretrained=True,
                num_classes=config.NUM_CLASSES,
                drop_path_rate=args.drop_path,
            ).to(device)
        except TypeError:
            model = timm.create_model(
                args.model_name,
                pretrained=True,
                num_classes=config.NUM_CLASSES,
            ).to(device)

        model_ema = ModelEmaV2(model, decay=args.ema_decay)
        criterion = nn.CrossEntropyLoss(label_smoothing=config.LABEL_SMOOTHING)
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=args.lr,
            weight_decay=config.WEIGHT_DECAY,
        )
        if 0 < args.warmup_epochs < args.epochs:
            warmup_sched = torch.optim.lr_scheduler.LinearLR(
                optimizer,
                start_factor=0.1,
                end_factor=1.0,
                total_iters=args.warmup_epochs,
            )
            cosine_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=args.epochs - args.warmup_epochs,
                eta_min=1e-6,
            )
            scheduler = torch.optim.lr_scheduler.SequentialLR(
                optimizer,
                schedulers=[warmup_sched, cosine_sched],
                milestones=[args.warmup_epochs],
            )
        else:
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=args.epochs,
                eta_min=1e-6,
            )
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

        ckpt_path = os.path.join(config.OUT_DIR, f"{safe_name}_fold{fold}.pth")
        best_acc = -1.0

        for epoch in range(1, args.epochs + 1):
            t0 = time.time()
            model.train()
            running_loss = 0.0
            n_samples = 0

            pbar = tqdm(
                train_loader,
                desc=f"Fold {fold} | Ep {epoch:02d}/{args.epochs:02d}",
                leave=False,
            )
            for images, labels in pbar:
                images = images.to(device, non_blocking=use_amp)
                labels = labels.to(device, non_blocking=use_amp)

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    logits = model(images)
                    loss = criterion(logits, labels)

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                model_ema.update(model)

                bs = labels.size(0)
                running_loss += float(loss.item()) * bs
                n_samples += bs
                if hasattr(pbar, "set_postfix"):
                    pbar.set_postfix(loss=f"{running_loss / n_samples:.4f}")

            scheduler.step()
            val_acc = evaluate_single_view(model, val_loader, device, use_amp)
            ema_acc = evaluate_single_view(model_ema.module, val_loader, device, use_amp)
            train_loss = running_loss / max(n_samples, 1)
            elapsed = time.time() - t0
            print(
                f"Epoch {epoch:02d}/{args.epochs:02d} | "
                f"train_loss={train_loss:.4f} | val_acc={val_acc:.5f} | "
                f"ema_acc={ema_acc:.5f} | time={elapsed:.1f}s"
            )

            epoch_best = max(val_acc, ema_acc)
            if epoch_best > best_acc:
                best_acc = epoch_best
                best_state = (
                    model_ema.module.state_dict()
                    if ema_acc >= val_acc
                    else model.state_dict()
                )
                torch.save(best_state, ckpt_path)

        model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
        fold_oof = predict_with_tta(model, val_loader, device)
        oof_probs[val_idx] = fold_oof
        fold_tta_acc = float((fold_oof.argmax(axis=1) == train_labels[val_idx]).mean())
        print(f"Fold {fold} best single-view acc={best_acc:.5f} | 8x TTA acc={fold_tta_acc:.5f}")

        fold_test = predict_with_tta(model, test_loader, device)
        test_probs += fold_test / config.NUM_FOLDS

    oof_acc = float((oof_probs.argmax(axis=1) == train_labels).mean())
    print(f"\n>>> Overall 5-Fold OOF TTA Accuracy ({args.model_name}): {oof_acc:.5f}")

    oof_path = os.path.join(config.OUT_DIR, f"{safe_name}_oof.npy")
    test_path = os.path.join(config.OUT_DIR, f"{safe_name}_test.npy")
    sub_path = os.path.join(config.OUT_DIR, f"sub_{safe_name}.csv")

    np.save(oof_path, oof_probs)
    np.save(test_path, test_probs)

    sub_df = pd.DataFrame({
        "id": test_ids,
        "label": test_probs.argmax(axis=1).astype(np.int64),
    })
    sub_df.to_csv(sub_path, index=False)
    print(f"Saved {oof_path}, {test_path}, and {sub_path}")


if __name__ == "__main__":
    main()
