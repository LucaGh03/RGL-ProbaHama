
# BloodMNIST (`proba-hama`) - Training & Ensembling Pipeline (Amalia)

Solutie modulara si reproductibila pentru clasificarea in 8 clase a celulelor sanguine (`28x28` RGB, metrica **Accuracy**), construita pe 3 familii arhitecturale diverse antrenate pe acelasi split 5-Fold fara leakage.

---

## Rezumat Metodologie

1. **EDA & Validare fara leakage:** Analiza exploratorie (`eda.py`) a identificat 9 perechi de imagini duplicate exacte in `train.npz` (`11,964` imagini, `11,955` unice) si faptul ca `test.npz["ids"]` este o permutare aleatoare a `0..5127`. Toate modelele folosesc exact acelasi split **5-Fold `StratifiedGroupKFold`** (`seed=42`, MD5 `3b1cd365782f0f48a9fa064f9f83462b`) grupat dupa hash-ul MD5 al imaginii (zero leakage intre train/val), iar predictiile de test sunt aliniate explicit la `sample_submission.csv` (`0..5127`).
2. **Preprocesare & Augmentari de microscopie:** Upscaling bicubic pe GPU (`28x28 -> 128x128 / 224x224`) cu augmentari adaptate frotiurilor sanguine: simetrii exacte D4 (rotiri 90 deg + flip H/V), rotatii continue `+/-180 deg` cu *reflection padding* (fara colturi negre), zoom simetric `[0.94, 1.06]` si *color jitter* conservator pentru a pastra semnalul de colorare Giemsa/Wright.
3. **Antrenare & Regularizare:** Cross-Entropy cu Label Smoothing (`0.05`, fara class-weighting pentru a nu distorsiona prior-urile pe Accuracy), Mixup usor (`alpha=0.2`, dezactivat in ultimele 4-5 epoci de *cooldown* pentru calibrare), AdamW cu Cosine Annealing + warmup, AMP FP16, EMA si **8x D4 Dihedral TTA**.
4. **Diversitate arhitecturala (5-Fold CV fiecare):**
   - **ConvNet modern:** `convnext_tiny.fb_in22k_ft_in1k` (`128x128`)
   - **Hierarchical Vision Transformer:** `swin_small_patch4_window7_224.ms_in22k_ft_in1k` (`224x224`, antrenare paralela 2-GPU pe fold-uri)
   - **Fused-MBConv + SE Attention CNN:** `tf_efficientnetv2_s.in21k_ft_in1k` (`224x224`, normalizare nativa `0.5/0.5`)
5. **Ensembling & Prevenire Overfitting:** Combinarea celor 3 familii printr-un blend scalar pe logiti optimizat prin **Nested 5-Fold CV** (BFGS NLL, 1 pondere scalara per model - eliminand overfitting-ul si shift-ul OOF->Test), imbunatatind atat scorul OOF CV (`0.98537`, -60 erori fata de baseline), cat si Public LB (`0.98461`).

---

## Rezultate (5-Fold OOF CV & Public LB)

| Etapa / Model | Rezolutie | 5-Fold OOF Acc (8x TTA) | OOF LogLoss | Erori OOF (/11,964) | Public LB |
|---|---:|---:|---:|---:|---:|
| Stage 1: `convnext_tiny` | `128x128` | `0.98036` *(No-TTA: `0.98061`)* | `0.09256` | `235` | `0.98020` |
| Stage 2: `swin_small_patch4_window7_224` | `224x224` | `0.98245` | `0.09116` | `210` | `0.98014` |
| Stage 2: `tf_efficientnetv2_s` | `224x224` | `0.98337` *(No-TTA: `0.98353`)* | `0.09197` | `199` | `0.98430` |
| Stage 3: Nested Calibrated Prob Blend | Ensemble (3) | `0.98521` | `0.05278` | `177` | `0.98409` |
| **Stage 3: Nested BFGS Scalar Logit Blend** | **Ensemble (3)** | **`0.98537`** | **`0.05511`** | **`175`** | **`0.98461`** |

- Ponderi normalizate invatate pe Nested CV (`nested_bfgs_logit_blend`): **`54.7% effnetv2_s_224` + `22.8% swin_small_224` + `22.4% convnext_tiny_128`**.
- Toate predictiile OOF (`11964x8`) si test (`5128x8`, sortate crescator dupa `id 0..5127`) au fost exportate pentru integrarea in Mega-Ensemble-ul echipei.
- Verificare pre-submisie (`verify_submission.py`): `5,128` randuri, `0` NaN-uri, aliniere exacta cu `sample_submission.csv`, deviatie maxima de clasa fata de distributia de train: **`0.11%`**.

---

## Structura Fisierelor

```text
.
|-- eda.py                              # Analiza exploratorie, duplicate MD5, verificare permutare test_ids
|-- train_stage1_convnext_tiny_128.py   # Stage 1: 5-Fold ConvNeXt-Tiny (128x128) pe Kaggle GPU
|-- train_stage2_swin_small_224.py      # Stage 2: 5-Fold Swin-Small (224x224), 2-GPU Parallel-Fold pe Kaggle
|-- train_effnetv2_s_224.py             # Stage 2: 5-Fold EfficientNetV2-S (224x224)
|-- colab_effnetv2_s_224.ipynb          # Notebook Google Colab gata de rulat pentru EfficientNetV2-S
|-- ensemble.py                         # Stage 3: Nested 5-Fold CV scalar logit/prob blending (CPU local)
`-- verify_submission.py                # Verificare automata pre-submisie (coloane, ID-uri, NaN, distributie)
```

---

## Reproducere Rapida

```bash
# 1. Verificare date & split CV (local CPU)
python eda.py
python train_effnetv2_s_224.py --sanity-check

# 2. Antrenare 5-Fold pe GPU (Kaggle / Colab)
python train_stage1_convnext_tiny_128.py
python train_stage2_swin_small_224.py
python train_effnetv2_s_224.py

# 3. Ensembling & verificare submisie (local CPU)
python ensemble.py
python verify_submission.py output/ensemble/submission_best_ensemble.csv
```
