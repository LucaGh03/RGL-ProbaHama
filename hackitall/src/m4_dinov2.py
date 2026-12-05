"""Model #4: DINOv2-Small (self-supervised ViT, excelent pe texturi microscopice) la 224x224.
Rulează: python src/m4_dinov2.py
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.trainer import run_training

CONFIG = {
    "device_mode": "auto",
    "exp_name": "m4_dinov2_small_224",
    "model_name": "vit_small_patch14_dinov2.lvd142m",
    "img_size": 224,
    "batch_size": 32,
    "batch_size_by_mode": {
        "local_gpu": 32,   # ~22M params, rapid pe RTX 4050
        "kaggle_gpu": 64,
        "kaggle_tpu": 64,
    },
    "epochs": 14,
    "warmup_epochs": 2,
    "clean_epochs": 3,
    "lr": 3e-4,
    "backbone_lr_mult": 0.1,  # fine-tuning fin pe DINOv2 (backbone lr = 3e-5)
    "weight_decay": 1e-2,
    "label_smoothing": 0.05,
    "drop_path_rate": 0.1,
    "use_mixup": True,
    "use_ema": True,
    "use_tta": True,
    "folds": [0, 1, 2, 3, 4],
    "skip_trained_folds": True,
    "seed": 42,
}

if __name__ == "__main__":
    run_training(CONFIG)
