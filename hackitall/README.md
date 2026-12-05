# Hackathon BloodMNIST — Clasificare Celule Sanguine (Proba HAMA)

Repo-ul echipei (3 persoane) pentru competiția **BloodMNIST (28×28 RGB, 8 clase, metrică Accuracy)**.

---

## 1. Conectare la repo-ul gol de GitHub (o singură dată)

### Cu GitHub Desktop (cel mai simplu pe Windows)
1. Instalează **GitHub Desktop** și conectează-te cu contul tău.
2. `File -> Add local repository...` și alege acest folder (`hackitall`).
3. Dacă întreabă să creeze un repo Git, apasă **Create a repository**, apoi **Publish repository** (sau setează remote-ul spre repo-ul vostru gol de pe GitHub).
4. Ceilalți 2 membri dau `File -> Clone repository...` pe laptopurile lor.

### Sau din terminal (dacă aveți `git` instalat)
```bash
git init -b main
git add .
git commit -m "Initial repo skeleton"
git remote add origin https://github.com/USER_VOSTRU/NUME_REPO.git
git push -u origin main
```

---

## 2. Regula de aur pe GitHub (ZERO conflicte între 3 persoane)

Fiecare membru editează **DOAR** fișierul cu prefixul lui:
- **Omul 1 (CNN-uri moderne):** editează doar `src/m1_cnn.py`
- **Omul 2 (ViT / Swin / DINOv2):** editează doar `src/m2_vit.py`
- **Omul 3 (Native 64×64 + Ensemble):** editează doar `src/m3_native.py` și rulează `src/ensemble.py`

Când termini un run complet pe 5 fold-uri, folosești **mereu** aceste 4 comenzi (sau butoanele *Pull → Commit → Push* din GitHub Desktop):
```bash
git pull
git add .
git commit -m "m1 convnext_small cv=0.9750"
git push
```
> Fișierele mari (`*.npz`, `checkpoints/*.pt`, `submissions/*.csv`) sunt blocate automat de `.gitignore` ca să nu strice GitHub-ul. Se urcă doar codul, `data/folds.csv` și predicțiile mici `preds/*.npy`.

---

## 3. Pașii de start (Ora 0 – 1)

1. **Instalare pachete (pe GPU local):**
   ```bash
   pip install -r requirements.txt
   ```
2. **Punerea datelor:** Descarcă de pe Kaggle `train.npz`, `test.npz` și `sample_submission.csv` și pune-le în folderul `data/`.
3. **Generare `folds.csv` (DOAR Omul 1, o singură dată!):**
   ```bash
   python src/00_eda_folds.py
   ```
   Apoi urcă `data/folds.csv` pe GitHub (`git add data/folds.csv`, `commit`, `push`), iar ceilalți 2 membri dau `git pull`.
4. **Primul Baseline (Omul 3):**
   ```bash
   python src/m3_native.py
   ```
   Salvează automat `preds/oof_m3_cifar_resnet34_64.npy`, `preds/test_m3_cifar_resnet34_64.npy` și `submissions/sub_m3_cifar_resnet34_64.csv` (validat automat!). Încărcați acest CSV pe Kaggle pentru a verifica pipeline-ul cap-coadă.

---

## 4. Cum rulăm pe Kaggle Notebooks (dacă cineva nu are GPU local)

1. Deschide un Notebook nou pe Kaggle din pagina competiției (`Settings -> Accelerator -> GPU T4 x2` sau `P100` + `Internet -> ON`).
2. În prima celulă, clonează repo-ul și rulează scriptul tău:
   ```bash
   !git clone https://github.com/USER_VOSTRU/NUME_REPO.git repo
   %cd repo
   !python src/m2_vit.py
   ```
   *(Scriptul detectează automat datele din `/kaggle/input/...`!)*
3. Testează mai întâi cu `"folds": [0]`. Dacă scorul e bun, schimbă `"folds": [0, 1, 2, 3, 4]`, rulează din nou, descarcă fișierele `preds/oof_*.npy` și `preds/test_*.npy` din panoul *Output* și urcă-le în repo pe GitHub.

### Schimbare rapidă între Local GPU / Kaggle GPU / Kaggle TPU
În `CONFIG` (sau prin variabila `DEVICE_MODE`), poți alege:
- `"auto"` (implicit — detectează singur dacă ești pe laptop, Kaggle GPU sau Kaggle TPU)
- `"local_gpu"` (GPU NVIDIA local, ex. RTX 4050 6GB)
- `"kaggle_gpu"` (recomandat pe Kaggle: `P100` sau `T4 x2` cu `DataParallel` automat)
- `"kaggle_tpu"` (folosește `torch_xla`; pe Kaggle recomandăm GPU în locul TPU pentru PyTorch/`timm`, iar TPU doar dacă rămâi fără cotă de GPU)

Exemplu din terminal / celulă Kaggle fără să editezi codul:
```bash
!DEVICE_MODE=kaggle_gpu python src/m2_vit.py
```

---

## 5. Ensembling Final (Omul 3)

După ce aveți mai multe perechi `oof_*.npy` + `test_*.npy` în `preds/` (dați `git pull` să le aveți pe toate):
```bash
python src/ensemble.py
```
Generează `submissions/submission_ensemble.csv`, optimizează ponderile cu Nested CV (fără overfitting) și afișează matricea de confuzie.

---

## 6. Evidența experimentelor & Descriere finală (de completat la final)

| Experiment | Model | Rezoluție | OOF Accuracy (5-Fold + D4 TTA) | Public LB |
|---|---|---|---|---|
| `m3_cifar_resnet34_64` | `cifar_resnet34` | 64×64 | _de completat_ | _de completat_ |
| `m1_convnext_small_224` | `convnext_small` | 224×224 | _de completat_ | _de completat_ |
| `m2_swin_base_224` | `swin_base` | 224×224 | _de completat_ | _de completat_ |
| **Ensemble Final** | Blend multi-familie | Multi-res | _de completat_ | _de completat_ |

### Scurtă descriere a abordării (5–10 rânduri pentru predare)
_(De completat în ultimele 30 de minute cu modelele finale, scorul CV și ponderile din `ensemble.py`.)_
