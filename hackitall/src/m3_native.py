"""Scriptul Omului 3: Arhitecturi rapide native pe rezoluție mică (CIFAR-ResNet / DenseNet).
Rulează foarte repede -> ideal ca primul BASELINE complet pe toate cele 5 fold-uri!
Rulează: python src/m3_native.py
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
    "exp_name": "m3_cifar_resnet34_64",
    # Alte modele recomandate după baseline:
    # - "cifar_densenet121" (img_size=64, batch_size=128)
    # - "densenet201" (img_size=128, batch_size=64, backbone_lr_mult=0.2)
    # - "cifar_resnet50" (img_size=64, batch_size=128)
    "model_name": "cifar_resnet34",
    "img_size": 64,
    "batch_size": 128,
    "batch_size_by_mode": {
        "local_gpu": 128,
        "kaggle_gpu": 256,
        "kaggle_tpu": 256,
    },
    "epochs": 25,
    "warmup_epochs": 2,
    "clean_epochs": 4,
    "lr": 1e-3,
    "backbone_lr_mult": 1.0,  # la CIFAR-ResNet antrenăm totul uniform cu lr mare
    "weight_decay": 1e-2,
    "label_smoothing": 0.05,
    "drop_path_rate": 0.0,
    "use_mixup": True,
    "use_ema": True,
    "use_tta": True,
    # Fiind foarte rapid (~câteva minute total), rulează direct pe toate 5 fold-urile ca baseline!
    "folds": [0, 1, 2, 3, 4],
    "seed": 42,
}

if __name__ == "__main__":
    run_training(CONFIG)
