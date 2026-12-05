"""Scriptul Omului 2: Vision Transformers & Foundation Models (Swin / DINOv2 / EVA-02).
Schimbă doar dicționarul CONFIG de mai jos și rulează: python src/m2_vit.py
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
    "exp_name": "m2_swin_base_224",
    # Alte modele excelente din familii diferite:
    # - "vit_base_patch14_dinov2.lvd142m" (atenție: folosește img_size=518 sau 224 cu patch14 -> 224/14=16 exact!)
    # - "eva02_small_patch14_336.mim_in22k_ft_in1k" (folosește img_size=336, batch_size=32)
    # - "swin_small_patch4_window7_224" (mai rapid dacă vrei iterație scurtă)
    "model_name": "swin_base_patch4_window7_224",
    "img_size": 224,
    "batch_size": 16,
    "batch_size_by_mode": {
        "local_gpu": 16,   # RTX 4050 6GB VRAM
        "kaggle_gpu": 32,  # Kaggle P100 / T4x2
        "kaggle_tpu": 32,
    },
    "epochs": 15,
    "warmup_epochs": 2,
    "clean_epochs": 3,
    "lr": 3e-4,
    "backbone_lr_mult": 0.15,
    "weight_decay": 1e-2,
    "label_smoothing": 0.05,
    "drop_path_rate": 0.15,
    "use_mixup": True,
    "use_ema": True,
    "use_tta": True,
    # Mai întâi testează rapid pe [0]. Dacă scorul e bun, pune [0, 1, 2, 3, 4]!
    "folds": [0],
    "seed": 42,
}

if __name__ == "__main__":
    run_training(CONFIG)
