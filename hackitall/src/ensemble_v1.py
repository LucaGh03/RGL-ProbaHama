"""Script de ensembling (Omul 3): combină toate preds/oof_*.npy și preds/test_*.npy -> submission_ensemble.csv."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.metrics import accuracy_score, confusion_matrix

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils import (
    CLASS_NAMES,
    PROJECT_ROOT,
    evaluate_and_report,
    find_data_dir,
    find_folds_csv,
    load_npz_data,
    save_and_validate_submission,
    seed_everything,
    softmax_np,
)


def _optimize_weights(preds_list: list[np.ndarray], y_true: np.ndarray, n_random: int = 300) -> np.ndarray:
    """Găsește ponderi >= 0 (sumă 1) care maximizează Accuracy (minimizează NLL + erori)."""
    k = len(preds_list)
    if k == 1:
        return np.array([1.0], dtype=np.float64)

    stacked = np.stack(preds_list, axis=0)  # (K, N, 8)
    best_w = np.ones(k, dtype=np.float64) / k
    best_acc = -1.0

    # Căutare Dirichlet pentru a găsi un punct de start bun
    rng = np.random.default_rng(42)
    candidates = [best_w]
    for i in range(k):
        one_hot = np.zeros(k, dtype=np.float64)
        one_hot[i] = 1.0
        candidates.append(one_hot)
    for _ in range(n_random):
        candidates.append(rng.dirichlet(np.ones(k)))

    for w in candidates:
        blend = np.tensordot(w, stacked, axes=(0, 0))
        acc = accuracy_score(y_true, np.argmax(blend, axis=1))
        if acc > best_acc:
            best_acc = acc
            best_w = w.copy()

    # Rafinare cu Nelder-Mead pe log-loss neted (evită platourile funcției accuracy)
    def loss_fn(raw_w: np.ndarray) -> float:
        w = np.clip(raw_w, 0.0, None)
        s = w.sum()
        if s <= 1e-12:
            return 1e9
        w = w / s
        blend = np.tensordot(w, stacked, axes=(0, 0))
        probs = softmax_np(blend) if blend.min() < 0 or blend.max() > 1.001 else np.clip(blend, 1e-7, 1.0)
        probs = probs / probs.sum(axis=1, keepdims=True)
        nll = -np.mean(np.log(probs[np.arange(len(y_true)), y_true] + 1e-12))
        acc = accuracy_score(y_true, np.argmax(blend, axis=1))
        return float(-acc + 0.05 * nll)

    res = minimize(loss_fn, best_w, method="Nelder-Mead", options={"maxiter": 400})
    w_opt = np.clip(res.x, 0.0, None)
    if w_opt.sum() > 1e-12:
        w_opt = w_opt / w_opt.sum()
        blend = np.tensordot(w_opt, stacked, axes=(0, 0))
        if accuracy_score(y_true, np.argmax(blend, axis=1)) >= best_acc:
            return w_opt
    return best_w


def _nested_cv_eval(preds_list: list[np.ndarray], y_true: np.ndarray, folds: np.ndarray) -> float:
    """Evaluează optimizarea de ponderi fără overfitting (Nested 5-Fold CV)."""
    oof_nested = np.zeros_like(preds_list[0])
    for f in sorted(np.unique(folds)):
        tr = folds != f
        va = folds == f
        tr_preds = [p[tr] for p in preds_list]
        va_preds = [p[va] for p in preds_list]
        w = _optimize_weights(tr_preds, y_true[tr], n_random=150)
        oof_nested[va] = np.tensordot(w, np.stack(va_preds, axis=0), axes=(0, 0))
    return float(accuracy_score(y_true, np.argmax(oof_nested, axis=1)))


def main() -> None:
    seed_everything(42)
    preds_dir = PROJECT_ROOT / "preds"
    oof_files = sorted(preds_dir.glob("oof_*.npy"))

    if not oof_files:
        raise FileNotFoundError(
            f"Nu există niciun fișier 'oof_*.npy' în {preds_dir}!\n"
            "Rulați mai întâi cel puțin un model pe toate cele 5 fold-uri (ex: python src/m3_native.py)."
        )

    data_dir = find_data_dir()
    _, _, _, _, test_ids = load_npz_data(data_dir)
    sample_sub = data_dir / "sample_submission.csv"

    folds_path = find_folds_csv(data_dir)
    folds_df = pd.read_csv(folds_path)
    y_true = folds_df["label"].to_numpy()
    folds = folds_df["fold"].to_numpy()

    names: list[str] = []
    oof_logits: list[np.ndarray] = []
    test_logits: list[np.ndarray] = []

    for oof_path in oof_files:
        exp_name = oof_path.stem[len("oof_") :]
        test_path = preds_dir / f"test_{exp_name}.npy"
        if not test_path.exists():
            print(f"[SKIP] Lipsește {test_path.name} pentru {oof_path.name}")
            continue
        oof_arr = np.load(oof_path)
        test_arr = np.load(test_path)
        if len(oof_arr) != len(y_true) or len(test_arr) != len(test_ids):
            print(f"[SKIP] Dimensiuni invalide pentru {exp_name}: oof={oof_arr.shape}, test={test_arr.shape}")
            continue
        names.append(exp_name)
        oof_logits.append(oof_arr)
        test_logits.append(test_arr)

    if not names:
        raise RuntimeError("Nu am găsit nicio pereche validă oof_<nume>.npy + test_<nume>.npy!")

    print("=" * 65)
    print(f"MODELE GĂSITE PENTRU ENSEMBLE ({len(names)}):")
    print("=" * 65)
    for name, oof_arr in zip(names, oof_logits):
        acc = accuracy_score(y_true, np.argmax(oof_arr, axis=1))
        print(f"  - {name:<35s} | OOF Acc: {acc:.4f} ({acc * 100:.2f}%)")

    if len(names) >= 2:
        print("\nAcord între predicțiile modelelor (cu cât e mai mic de 1.0, cu atât e mai mare diversitatea):")
        hard_preds = [np.argmax(arr, axis=1) for arr in oof_logits]
        agree = np.zeros((len(names), len(names)))
        for i in range(len(names)):
            for j in range(len(names)):
                agree[i, j] = np.mean(hard_preds[i] == hard_preds[j])
        print(pd.DataFrame(agree, index=names, columns=names).round(4).to_string())

    oof_probs = [softmax_np(x) for x in oof_logits]
    test_probs = [softmax_np(x) for x in test_logits]

    strategies: list[tuple[str, float, np.ndarray, np.ndarray, np.ndarray]] = []

    # 1. Medie egală în spațiul probabilităților și logiților
    w_eq = np.ones(len(names), dtype=np.float64) / len(names)
    eq_prob_oof = np.mean(oof_probs, axis=0)
    eq_prob_test = np.mean(test_probs, axis=0)
    strategies.append(("Equal_Probs", float(accuracy_score(y_true, np.argmax(eq_prob_oof, axis=1))), w_eq, eq_prob_oof, eq_prob_test))

    eq_log_oof = np.mean(oof_logits, axis=0)
    eq_log_test = np.mean(test_logits, axis=0)
    strategies.append(("Equal_Logits", float(accuracy_score(y_true, np.argmax(eq_log_oof, axis=1))), w_eq, eq_log_oof, eq_log_test))

    # 2. Ponderi optimizate cu verificare Nested CV (dacă avem >= 2 modele)
    if len(names) >= 2:
        w_prob = _optimize_weights(oof_probs, y_true)
        nested_prob = _nested_cv_eval(oof_probs, y_true, folds)
        opt_prob_oof = np.tensordot(w_prob, np.stack(oof_probs, axis=0), axes=(0, 0))
        opt_prob_test = np.tensordot(w_prob, np.stack(test_probs, axis=0), axes=(0, 0))
        strategies.append(("Weighted_Probs", nested_prob, w_prob, opt_prob_oof, opt_prob_test))

        w_log = _optimize_weights(oof_logits, y_true)
        nested_log = _nested_cv_eval(oof_logits, y_true, folds)
        opt_log_oof = np.tensordot(w_log, np.stack(oof_logits, axis=0), axes=(0, 0))
        opt_log_test = np.tensordot(w_log, np.stack(test_logits, axis=0), axes=(0, 0))
        strategies.append(("Weighted_Logits", nested_log, w_log, opt_log_oof, opt_log_test))

    print("\nComparație strategii de Ensemble (scor validat fără overfitting):")
    for strat_name, score, w, _, _ in strategies:
        w_str = ", ".join(f"{n}:{val:.2f}" for n, val in zip(names, w))
        print(f"  * {strat_name:<16s} | Score: {score:.4f} | Ponderi: [{w_str}]")

    best_name, _, best_w, best_oof, best_test = max(strategies, key=lambda x: x[1])
    print(f"\n>>> STRATEGIA ALEASĂ: {best_name}")
    for n, val in zip(names, best_w):
        print(f"    {n:<35s}: {val:.3f}")

    evaluate_and_report(y_true, best_oof, title=f"ENSEMBLE FINAL ({best_name})")

    # Top 5 cele mai frecvente confuzii
    cm = confusion_matrix(y_true, np.argmax(best_oof, axis=1), labels=list(range(8)))
    errors = []
    for i in range(8):
        for j in range(8):
            if i != j and cm[i, j] > 0:
                errors.append((int(cm[i, j]), i, j))
    errors.sort(reverse=True)
    if errors:
        print("\nTop confuzii de investigat (real -> prezis):")
        for cnt, i, j in errors[:5]:
            print(f"  - {cnt:3d} imagini: [{i}] {CLASS_NAMES[i]} -> [{j}] {CLASS_NAMES[j]}")

    out_path = PROJECT_ROOT / "submissions" / "submission_ensemble.csv"
    save_and_validate_submission(
        test_ids=test_ids,
        test_logits=best_test,
        out_path=out_path,
        sample_sub_path=sample_sub if sample_sub.exists() else None,
    )


if __name__ == "__main__":
    main()
