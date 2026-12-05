# Proba HAMA (BloodMNIST) — Clasificare Multi-Clasă de Celule Sanguine

Soluție reproductibilă în **PyTorch / `timm` / Albumentations** pentru clasificarea imaginilor microscopice de celule sanguine (**BloodMNIST**, $28 \times 28$ RGB, 8 clase, metrică **Accuracy**).

---

## Descrierea abordării (pentru predare)

Am construit un pipeline reproductibil de 5-Fold Cross-Validation fără data leakage: verificarea duplicatelor prin hash MD5 a identificat 9 imagini duplicate în setul de antrenare (`11.964` imagini), motiv pentru care am generat un split `StratifiedGroupKFold(n_splits=5, random_state=42)` comun în `data/folds.csv`. Pentru a rezolva constrângerea rezoluției mici ($28 \times 28$), am combinat două paradigme complementare: transfer learning cu upsampling bicubic la $224 \times 224$ (`EfficientNetV2-M`, `Swin-Base`, `ConvNeXt-Small`, `DINOv2-Small`) și o arhitectură nativă CIFAR-style fără max-pooling inițial (`CIFAR-ResNet34` la $64 \times 64$). Antrenarea a folosit augmentări $D_4$-invariante (rotații $90^\circ$/arbitrare cu border reflect, flip-uri H/V, ajustări ușoare de luminozitate/contrast fără alterarea culorii granulelor), `AdamW` cu differential learning rate, `CosineAnnealingLR` cu warmup, `MixUp`/`CutMix` dezactivat în ultimele epoci, `Label Smoothing (0.05)` și `ModelEmaV2`. La inferență am aplicat **8× $D_4$ Test-Time Augmentation** pe toate simetriile dihedrale, iar predicțiile finale au fost combinate prin **Temperature Scaling + optimizare convexă SLSQP pe Log-Loss**, validate strict cu **Nested 5-Fold CV** (`0.98596` Nested CV / `0.98638` OOF Accuracy / `0.98472` Public LB).

---

## 1. Validare și Date

* **Set de date:** `11.964` imagini Train (`uint8`, $28 \times 28 \times 3$), `5.128` imagini Test, 8 clase (`0`–`7`: *basophil, eosinophil, erythroblast, immature_granulocyte, lymphocyte, monocyte, neutrophil, platelet*).
* **Control anti-leakage:** [`src/00_eda_folds.py`](src/00_eda_folds.py) calculează hash-ul MD5 al fiecărei imagini, detectează cele 9 duplicate exacte din train și le grupează în același fold folosind `StratifiedGroupKFold` (`data/folds.csv`, seed `42`).
* **Preprocesare & Augmentări:** upsampling `cv2.INTER_CUBIC` ($64 \times 64$ sau $224 \times 224$), `RandomRotate90`, `HorizontalFlip`, `VerticalFlip`, `Rotate(±45°, BORDER_REFLECT_101)`, `RandomBrightnessContrast(0.1)` (păstrând fidelitatea colorației celulare).

---

## 2. Modele Antrenate (5-Fold + 8× $D_4$ TTA) & Rezultate

| Experiment | Arhitectură (`timm` / nativ) | Rezoluție | OOF Accuracy (N=11.964) | Temp. `T` | NLL Calibrat | Pondere Ensemble #1 |
|---|---|---:|---:|---:|---:|---:|
| `c4_effnetv2m_224` | `tf_efficientnetv2_m.in21k_ft_in1k` | 224×224 | **0.98479** | 0.633 | 0.05534 | **0.4846** |
| `m2_swin_base_224` | `swin_base_patch4_window7_224` | 224×224 | **0.98395** | 0.716 | 0.06680 | **0.2376** |
| `m1_convnext_small_224` | `convnext_small.fb_in22k_ft_in1k` | 224×224 | **0.98337** | 0.752 | 0.06999 | **0.0768** |
| `m3_cifar_resnet34_64` | `cifar_resnet34` (stem 3×3, stride 1) | 64×64 | **0.98069** | 0.658 | 0.06466 | **0.2011** |
| `m4_dinov2_small_224` | `vit_small_patch14_dinov2.lvd142m` | 224×224 | **0.97693** | 0.728 | 0.08185 | 0.0000 |

### Submisii Finale (Temp-Scaled Nested 5-Fold CV SLSQP)

| Submisie | Modele incluse | Nested 5-Fold CV Acc | Nested NLL | Full OOF Acc | Public LB |
|---|---|---:|---:|---:|---:|
| `submission_ensemble_best_cv.csv` *(și `submission_ensemble.csv`)* | `c4_effnetv2m` + `m2_swin_base` + `m3_cifar_resnet34` + `m1_convnext_small` | **0.98596** | **0.04971** | **0.98638** | **0.98472** |
| `submission_ensemble_top_models.csv` | `c4_effnetv2m` (0.5750) + `m2_swin_base` (0.2832) + `m1_convnext_small` (0.1418) | **0.98613** | 0.05073 | 0.98629 | 0.98442 |

---

## 3. Structura Proiectului

```text
hackitall/
├── requirements.txt          # Dependențe Python
├── data/
│   └── folds.csv             # Split 5-Fold StratifiedGroupKFold (seed=42)
├── preds/                    # Predicții OOF (11964, 8) și Test (5128, 8) cu D4 TTA
├── src/
│   ├── utils.py              # seed_everything, detectare runtime/date, D4 TTA, validator submisie
│   ├── trainer.py            # Engine comun de antrenare (AMP, EMA, MixUp/CutMix, cosine warmup)
│   ├── 00_eda_folds.py       # EDA rapid, verificare duplicate MD5 și generare folds.csv
│   ├── m1_cnn.py             # Config & antrenare ConvNeXt-Small (224x224)
│   ├── m2_vit.py             # Config & antrenare Swin-Base (224x224)
│   ├── m3_native.py          # Config & antrenare CIFAR-ResNet34 (64x64)
│   ├── m4_dinov2.py          # Config & antrenare DINOv2-Small (224x224)
│   ├── ensemble.py           # Temperature Scaling + Nested 5-Fold CV SLSQP + Meta-Stacking
│   └── ensemble_v1.py        # Versiunea inițială de ensembling (Nelder-Mead)
└── README.md
```

---

## 4. Reproducere pas cu pas

1. **Instalare dependențe:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Plasare date:** copiați `train.npz`, `test.npz` și `sample_submission.csv` în `data/`.
3. **Generare fold-uri (dacă nu folosiți `data/folds.csv` inclus):**
   ```bash
   python src/00_eda_folds.py
   ```
4. **Antrenare modele (5-Fold + 8× $D_4$ TTA, cu auto-detecție `local_gpu` / `kaggle_gpu` / `kaggle_tpu`):**
   ```bash
   python src/m3_native.py    # CIFAR-ResNet34 (64x64)
   python src/m1_cnn.py       # ConvNeXt-Small (224x224)
   python src/m2_vit.py       # Swin-Base (224x224) — pe Kaggle: DEVICE_MODE=kaggle_gpu
   python src/m4_dinov2.py    # DINOv2-Small (224x224)
   ```
   Pentru `c4_effnetv2m_224` (`tf_efficientnetv2_m.in21k_ft_in1k`, $224 \times 224$, `epochs=15`, `batch_size=32`/`64`, `lr=5e-4`, `backbone_lr_mult=0.2`, `folds=[0,1,2,3,4]`), rulați `run_training(CONFIG)` via `src/trainer.py`.
5. **Ensembling & generare submisii validate:**
   ```bash
   python src/ensemble.py
   ```
   Generează și validează strict (coloane `id,label`, aliniere la `sample_submission.csv`, 5.128 rânduri, valori întregi `0–7`, fără NaN) fișierele din `submissions/`.
