"""Scriptul Omului 1: CNN-uri moderne (ConvNeXt / EfficientNetV2 / SEResNeXt).
Schimbă doar dicționarul CONFIG de mai jos și rulează: python src/m1_cnn.py
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.trainer import run_training

CONFIG = {
    # Unde rulează codul: "auto" | "local_gpu" | "kaggle_gpu" | "kaggle_tpu"
    "device_mode": "auto",
    # Nume unic al experimentului (determină numele fișierelor din preds/)
    "exp_name": "m1_convnext_small_224",
    # Alte modele recomandate după ce validezi primul run:
    # - "tf_efficientnetv2_m.in21k_ft_in1k"
    # - "convnext_base.fb_in22k_ft_in1k"
    # - "seresnext50_32x4d"
    "model_name": "convnext_small.fb_in22k_ft_in1k",
    "img_size": 224,
    "batch_size": 32,
    "batch_size_by_mode": {
        "local_gpu": 32,   # RTX 4050 6GB VRAM
        "kaggle_gpu": 64,  # Kaggle P100 / T4x2
        "kaggle_tpu": 64,
    },
    "epochs": 15,
    "warmup_epochs": 2,
    "clean_epochs": 3,  # ultimele 3 epoci fără MixUp (fine-tuning curat)
    "lr": 5e-4,
    "backbone_lr_mult": 0.2,
    "weight_decay": 1e-2,
    "label_smoothing": 0.05,
    "drop_path_rate": 0.1,
    "use_mixup": True,
    "use_ema": True,
    "use_tta": True,  # D4 Test-Time Augmentation (8x)
    # Mai întâi testează rapid pe [0]. Dacă scorul e bun, pune [0, 1, 2, 3, 4]!
    "folds": [0, 1, 2, 3, 4],
    "skip_trained_folds": True,  # sare peste fold-urile deja salvate în checkpoints/
    "seed": 42,
}

if __name__ == "__main__":
    run_training(CONFIG)
