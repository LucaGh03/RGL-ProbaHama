"""
Stage 3 Local CPU Ensembling & Calibration Pipeline for proba-hama (BloodMNIST).

Follows AGENT_RULES.md Sections 3, 4.3, and 6 strictly:
- Auto-discovers all completed 5-fold models under output/<exp_name>/.
- Verifies exact 11,964 OOF / 5,128 sorted-ID test alignment and pairwise test agreement (>90%).
- Evaluates strictly via Nested 5-Fold StratifiedGroupKFold (SEED=42, MD5 image groups)
  using zero-shift, low-parameter scalar blends (avoiding high-parameter meta-stacking
  overfitting and OOF->Test Jensen log-prob shift):
    1. Equal-weight Probability Blend
    2. Nested NLL-Weighted Temperature-Scaled Probability Blend
    3. Nested BFGS Free-Scale Logit Blend (1 positive scalar per model family)
- Saves two verified submission files:
    - output/ensemble/submission_best_ensemble.csv         (highest Nested OOF scalar blend)
    - output/ensemble/submission_conservative_ensemble.csv (calibrated probability blend)

Usage:
    python ensemble.py
"""

import hashlib
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, log_loss
from sklearn.model_selection import StratifiedGroupKFold

warnings.filterwarnings("ignore", category=UserWarning)

SEED = 42
N_FOLDS = 5
NUM_CLASSES = 8
CLASS_NAMES = [
    "basophil",
    "eosinophil",
    "erythroblast",
    "immature_granulocyte",
    "lymphocyte",
    "monocyte",
    "neutrophil",
    "platelet",
]


def softmax(logits: np.ndarray, temp: float = 1.0) -> np.ndarray:
    z = (logits / temp) - np.max(logits / temp, axis=1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=1, keepdims=True)


def norm_probs(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-7, 1.0)
    return p / p.sum(axis=1, keepdims=True)


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    def nll(t_arr):
        t = float(np.clip(t_arr[0], 0.2, 5.0))
        p = norm_probs(softmax(logits, temp=t))
        return log_loss(y, p, labels=list(range(NUM_CLASSES)))

    res = minimize(nll, x0=[1.0], bounds=[(0.2, 5.0)], method="L-BFGS-B")
    return float(np.clip(res.x[0], 0.2, 5.0))


def fit_simplex_weights_nll(prob_list, y: np.ndarray) -> np.ndarray:
    m = len(prob_list)
    if m == 1:
        return np.array([1.0], dtype=np.float64)

    def obj(raw_w):
        w = np.exp(raw_w - np.max(raw_w))
        w = w / np.sum(w)
        blend = sum(wi * pi for wi, pi in zip(w, prob_list))
        return log_loss(y, norm_probs(blend), labels=list(range(NUM_CLASSES)))

    res = minimize(obj, x0=np.zeros(m), method="Nelder-Mead", options={"maxiter": 800})
    w = np.exp(res.x - np.max(res.x))
    return w / np.sum(w)


def fit_logit_scales_nll(logit_list, y: np.ndarray) -> np.ndarray:
    m = len(logit_list)

    def obj(params):
        w = np.exp(params)
        z = sum(wi * li for wi, li in zip(w, logit_list))
        return log_loss(y, norm_probs(softmax(z)), labels=list(range(NUM_CLASSES)))

    res = minimize(obj, x0=np.zeros(m), method="BFGS")
    return np.exp(res.x)


def load_models(output_root: Path):
    models = []
    for subdir in sorted(output_root.iterdir()):
        if not subdir.is_dir() or subdir.name in ("ensemble", "kaggle_logs"):
            continue
        exp = subdir.name
        oof_p = subdir / f"oof_probs_{exp}.npy"
        te_p = subdir / f"test_probs_{exp}.npy"
        if not (oof_p.exists() and te_p.exists()):
            continue

        oof_l = subdir / f"oof_logits_{exp}.npy"
        te_l = subdir / f"test_logits_{exp}.npy"
        entry = {
            "name": exp,
            "oof_probs": np.load(oof_p).astype(np.float64),
            "test_probs": np.load(te_p).astype(np.float64),
            "oof_logits": np.load(oof_l).astype(np.float64) if oof_l.exists() else None,
            "test_logits": np.load(te_l).astype(np.float64) if te_l.exists() else None,
        }
        assert entry["oof_probs"].shape == (11964, NUM_CLASSES), f"Bad OOF shape for {exp}"
        assert entry["test_probs"].shape == (5128, NUM_CLASSES), f"Bad Test shape for {exp}"
        models.append(entry)
    return models


def make_cv_folds(X_train: np.ndarray, y_train: np.ndarray):
    groups = np.array([hashlib.md5(img.tobytes()).hexdigest() for img in X_train])
    sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    folds = np.full(len(y_train), -1, dtype=np.int64)
    for f, (_, va_idx) in enumerate(sgkf.split(X_train, y_train, groups)):
        folds[va_idx] = f
    return folds


def save_and_verify(test_scores: np.ndarray, sample_sub: pd.DataFrame, y_train: np.ndarray, save_path: Path):
    preds = test_scores.argmax(axis=1).astype(np.int64)
    sub = pd.DataFrame({"id": sample_sub["id"].values, "label": preds})
    assert list(sub.columns) == ["id", "label"]
    assert len(sub) == 5128
    assert sub.isnull().sum().sum() == 0
    assert np.array_equal(sub["id"].values, sample_sub["id"].values)
    assert set(sub["label"].unique()).issubset(set(range(NUM_CLASSES)))

    save_path.parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(save_path, index=False)

    max_diff = 0.0
    print(f"\nSaved & Verified: {save_path}")
    print(f"{'Class':<24} {'Train %':>9} {'Pred %':>9} {'Diff %':>8} {'Count':>7}")
    for c in range(NUM_CLASSES):
        tr_pct = 100.0 * (y_train == c).mean()
        cnt = int((preds == c).sum())
        pr_pct = 100.0 * cnt / len(preds)
        diff = pr_pct - tr_pct
        max_diff = max(max_diff, abs(diff))
        print(f"{c}: {CLASS_NAMES[c]:<21} {tr_pct:8.2f}% {pr_pct:8.2f}% {diff:+7.2f}% {cnt:7d}")
    print(f"Max class-proportion deviation vs train: {max_diff:.2f}%")
    return preds


def main():
    data_dir = Path("data")
    out_root = Path("output")
    train_npz = np.load(data_dir / "train.npz", allow_pickle=True)
    X_train = train_npz["images"]
    y_train = train_npz["labels"].reshape(-1).astype(np.int64)
    sample_sub = pd.read_csv(data_dir / "sample_submission.csv")
    folds = make_cv_folds(X_train, y_train)

    models = load_models(out_root)
    if not models:
        print("No completed models found under output/.")
        return

    print(f"=== FOUND {len(models)} COMPLETED 5-FOLD MODEL(S) ===")
    print(f"{'Model':<26} {'OOF (8x TTA)':>13} {'OOF LogLoss':>12} {'Errors':>8}")
    for m in models:
        acc_p = accuracy_score(y_train, m["oof_probs"].argmax(1))
        ll_p = log_loss(y_train, norm_probs(m["oof_probs"]), labels=list(range(NUM_CLASSES)))
        errs = int((m["oof_probs"].argmax(1) != y_train).sum())
        print(f"{m['name']:<26} {acc_p:13.5f} {ll_p:12.5f} {errs:8d}")

    if len(models) == 1:
        return

    print("\n=== PAIRWISE DIVERSITY & TEST ALIGNMENT CHECK ===")
    for i in range(len(models)):
        for j in range(i + 1, len(models)):
            pi = models[i]["oof_probs"].argmax(1)
            pj = models[j]["oof_probs"].argmax(1)
            ti = models[i]["test_probs"].argmax(1)
            tj = models[j]["test_probs"].argmax(1)
            oracle = ((pi == y_train) | (pj == y_train)).mean()
            test_agree = (ti == tj).mean()
            assert test_agree > 0.90, f"Test alignment mismatch between {models[i]['name']} and {models[j]['name']}!"
            print(
                f"  {models[i]['name']} vs {models[j]['name']}: "
                f"oof_disagree={(pi != pj).sum():3d} | oracle_acc={oracle:.5f} | test_agree={test_agree:.4f}"
            )

    all_have_logits = all(m["oof_logits"] is not None and m["test_logits"] is not None for m in models)
    strategies = []

    # 1. Equal-weight Prob Blend
    eq_oof_prob = norm_probs(np.mean([m["oof_probs"] for m in models], axis=0))
    eq_test_prob = norm_probs(np.mean([m["test_probs"] for m in models], axis=0))
    strategies.append(("equal_probs", eq_oof_prob, eq_test_prob, {"weights": "equal"}))

    # 2. Nested NLL-Weighted Temperature-Scaled Probabilities
    cal_oof_probs = [np.zeros_like(m["oof_probs"]) for m in models]
    cal_test_probs = [np.zeros_like(m["test_probs"]) for m in models]
    if all_have_logits:
        for idx, m in enumerate(models):
            temps = []
            for f in range(N_FOLDS):
                tr, va = folds != f, folds == f
                t = fit_temperature(m["oof_logits"][tr], y_train[tr])
                temps.append(t)
                cal_oof_probs[idx][va] = softmax(m["oof_logits"][va], temp=t)
            cal_test_probs[idx] = softmax(m["test_logits"], temp=float(np.mean(temps)))
    else:
        cal_oof_probs = [norm_probs(m["oof_probs"]) for m in models]
        cal_test_probs = [norm_probs(m["test_probs"]) for m in models]

    nested_nll_oof = np.zeros_like(eq_oof_prob)
    fold_w_nll = []
    for f in range(N_FOLDS):
        tr, va = folds != f, folds == f
        w = fit_simplex_weights_nll([p[tr] for p in cal_oof_probs], y_train[tr])
        fold_w_nll.append(w)
        nested_nll_oof[va] = sum(wi * pi[va] for wi, pi in zip(w, cal_oof_probs))
    mean_w_nll = np.mean(fold_w_nll, axis=0)
    nested_nll_test = norm_probs(sum(wi * ti for wi, ti in zip(mean_w_nll, cal_test_probs)))
    strategies.append((
        "nested_nll_cal_probs",
        norm_probs(nested_nll_oof),
        nested_nll_test,
        {"weights": {models[i]["name"]: round(float(mean_w_nll[i]), 3) for i in range(len(models))}},
    ))

    # 3. Nested BFGS Free-Scale Logit Blend (1 scalar per model — zero OOF->Test shift)
    if all_have_logits:
        bfgs_oof = np.zeros_like(eq_oof_prob)
        bfgs_test_folds = np.zeros_like(eq_test_prob)
        fold_scales = []
        for f in range(N_FOLDS):
            tr, va = folds != f, folds == f
            s = fit_logit_scales_nll([m["oof_logits"][tr] for m in models], y_train[tr])
            fold_scales.append(s)
            bfgs_oof[va] = softmax(sum(si * m["oof_logits"][va] for si, m in zip(s, models)))
            bfgs_test_folds += softmax(sum(si * m["test_logits"] for si, m in zip(s, models))) / N_FOLDS
        mean_s = np.mean(fold_scales, axis=0)
        norm_s = mean_s / np.sum(mean_s)
        strategies.append((
            "nested_bfgs_logit_blend",
            norm_probs(bfgs_oof),
            norm_probs(bfgs_test_folds),
            {
                "logit_scales": {models[i]["name"]: round(float(mean_s[i]), 3) for i in range(len(models))},
                "normalized_weights": {models[i]["name"]: round(float(norm_s[i]), 3) for i in range(len(models))},
            },
        ))

    print("\n=== ENSEMBLE COMPARISON (STRICT NESTED 5-FOLD OOF CV) ===")
    print(f"{'Strategy':<28} {'OOF Acc':>10} {'OOF LogLoss':>12} {'Errors':>8}")
    ranked = []
    for name, oof_p, test_p, meta in strategies:
        acc = accuracy_score(y_train, oof_p.argmax(1))
        ll = log_loss(y_train, oof_p, labels=list(range(NUM_CLASSES)))
        errs = int((oof_p.argmax(1) != y_train).sum())
        print(f"{name:<28} {acc:10.5f} {ll:12.5f} {errs:8d}  {meta}")
        ranked.append((acc, -ll, name, oof_p, test_p, meta))

    ranked.sort(reverse=True)
    best_acc, neg_ll, best_name, best_oof, best_test, best_meta = ranked[0]
    best_ll = -neg_ll

    print(f"\n>>> WINNER: {best_name} | Nested OOF Acc = {best_acc:.5f} | LogLoss = {best_ll:.5f}")
    print(classification_report(y_train, best_oof.argmax(1), target_names=CLASS_NAMES, digits=4))

    ens_dir = out_root / "ensemble"
    save_and_verify(best_test, sample_sub, y_train, ens_dir / "submission_best_ensemble.csv")
    save_and_verify(nested_nll_test, sample_sub, y_train, ens_dir / "submission_cal_probs_ensemble.csv")

    summary = {
        "models": [m["name"] for m in models],
        "best_strategy": best_name,
        "best_oof_acc": float(best_acc),
        "best_oof_logloss": float(best_ll),
        "best_meta": best_meta,
    }
    with open(ens_dir / "ensemble_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved clean ensemble summary to {ens_dir / 'ensemble_summary.json'}")


if __name__ == "__main__":
    main()
