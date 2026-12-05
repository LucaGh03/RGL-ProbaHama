# BloodMNIST 8-Class Blood Cell Classification (ML Hackathon)

Modular PyTorch + `timm` pipeline for 8-class peripheral blood cell microscopy classification (`28×28` RGB images), built for reproducible 5-Fold Cross-Validation, 8× D4 Test-Time Augmentation (TTA), and multi-architecture probability ensembling.

## Approach
- **Validation:** Deterministic 5-Fold Stratified CV (`outputs/folds.csv`, `SEED=42`) shared across all models for leak-free Out-Of-Fold (OOF) alignment.
- **Preprocessing & Augmentations (`dataset.py`):** Bicubic upsampling to `224×224`, ImageNet normalization, full D4 dihedral symmetry group (horizontal/vertical flips + 90° rotations), subtle `RandomResizedCrop` (`0.88–1.0`), and conservative `ColorJitter` preserving cell staining.
- **Training (`train.py`):** Pretrained `timm` backbones trained with AMP (`torch.amp`), `CrossEntropyLoss(label_smoothing=0.05)`, `AdamW`, Linear Warmup + Cosine Annealing LR schedule, gradient clipping, `drop_path_rate=0.15`, and `ModelEmaV2` (saving the best checkpoint per fold between raw and EMA weights).
- **Inference:** 8× D4 TTA averaging softmax probabilities across all 4 rotations × 2 flips.
- **Ensembling (`ensemble.py`):** Pairwise test-set alignment check, per-model **Temperature Scaling**, and convex **SLSQP** Log-Loss weight optimization inside **Nested 5-Fold CV**, automatically selecting the best blend (`prob` vs `log-prob`) and exporting both weighted (`sub_ensemble.csv`) and conservative equal-weight (`sub_ensemble_equal.csv`) submissions.

## Project Structure
- `config.py` — Centralized hyperparameters and paths.
- `make_folds.py` — Generates deterministic 5-Fold split (`outputs/folds.csv`).
- `dataset.py` — PyTorch `Dataset`, D4 augmentations, and `predict_with_tta`.
- `train.py` — End-to-end 5-Fold training, OOF/test inference, and submission export.
- `ensemble.py` — Multi-format OOF/test discovery, alignment verification, Temperature Scaling + Nested CV SLSQP ensembling.
- `run_all.py` — Single-command runner (`make_folds.py` → `train.py` → `ensemble.py`).

## Quick Start
```bash
# Install dependencies
pip install torch torchvision timm scikit-learn scipy pandas numpy tqdm

# Run full pipeline (default: convnext_tiny)
python run_all.py

# Train another backbone and update the ensemble
python run_all.py --model_name seresnext50_32x4d --epochs 18 --batch_size 64 --lr 3e-4
```

## Results
- **Single-model baseline (`convnext_tiny`):** `0.97802` OOF CV / `0.97586` Public LB
- **Diverse single models:** `seresnext50_32x4d` (`0.98328` OOF), `coatnet_0_rw_224` (`0.98161` OOF / `0.98162` LB), `swin_small_224` (`0.98245` OOF), `effnetv2_m_224` (`0.98479` OOF)
- **Final Temp-Scaled Nested 5-Fold CV Ensemble (`effnetv2_m` + `seresnext50` + `swin_small`):** **`0.98663` Nested CV / `0.98584` Public LB**
