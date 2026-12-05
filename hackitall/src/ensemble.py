"""Script avansat de ensembling: Temperature Scaling + Nested 5-Fold CV SLSQP + Meta-Stacking.
Vechiul script a fost păstrat intact în src/ensemble_v1.py.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, log_loss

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

ALL_LABELS = list(range(len(CLASS_NAMES)))


def ensure_logits(arr: np.ndarray) -> tuple[np.ndarray, str]:
    """Detectează automat dacă fișierul .npy conține probabilități (0..1, sum=1) sau logiți."""
    arr64 = arr.astype(np.float64)
    if arr64.min() >= -1e-5 and arr64.max() <= 1.0 + 1e-5:
        row_sums = arr64.sum(axis=1)
        if np.allclose(row_sums, 1.0, atol=1e-2):
            logits = np.log(np.clip(arr64, 1e-7, 1.0))
            return logits, "PROBS->LOGITS"
    return arr64, "LOGITS"


def _fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    """Calibrează temperatura T pe logiți minimizând Log-Loss-ul (NLL)."""
    res = minimize_scalar(
        lambda t: float(log_loss(y, softmax_np(logits / t), labels=ALL_LABELS)),
        bounds=(0.15, 5.0),
        method="bounded",
    )
    return float(res.x)


def _fit_slsqp_probs(probs_list: list[np.ndarray], y: np.ndarray) -> np.ndarray:
    """Optimizează ponderi >= 0 (sumă 1) pe probabilități calibrate minimizând NLL."""
    k = len(probs_list)
    if k == 1:
        return np.array([1.0], dtype=np.float64)
    stacked = np.stack(probs_list, axis=0)

    def obj(w: np.ndarray) -> float:
        p = np.clip(np.tensordot(w, stacked, axes=(0, 0)), 1e-7, 1.0)
        p = p / p.sum(axis=1, keepdims=True)
        return float(log_loss(y, p, labels=ALL_LABELS))

    res = minimize(
        obj,
        np.ones(k, dtype=np.float64) / k,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * k,
        constraints={"type": "eq", "fun": lambda w: float(w.sum() - 1.0)},
    )
    w = np.clip(res.x, 0.0, None)
    if res.success and w.sum() > 1e-12:
        return w / w.sum()
    return np.ones(k, dtype=np.float64) / k


def _fit_slsqp_logits(scaled_logits_list: list[np.ndarray], y: np.ndarray) -> np.ndarray:
    """Optimizează ponderi >= 0 (sumă 1) pe logiți calibrați (medie geometrică) minimizând NLL."""
    k = len(scaled_logits_list)
    if k == 1:
        return np.array([1.0], dtype=np.float64)
    stacked = np.stack(scaled_logits_list, axis=0)

    def obj(w: np.ndarray) -> float:
        blend = np.tensordot(w, stacked, axes=(0, 0))
        p = np.clip(softmax_np(blend), 1e-7, 1.0)
        return float(log_loss(y, p, labels=ALL_LABELS))

    res = minimize(
        obj,
        np.ones(k, dtype=np.float64) / k,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * k,
        constraints={"type": "eq", "fun": lambda w: float(w.sum() - 1.0)},
    )
    w = np.clip(res.x, 0.0, None)
    if res.success and w.sum() > 1e-12:
        return w / w.sum()
    return np.ones(k, dtype=np.float64) / k


def _log_probs_from_logits(logits: np.ndarray) -> np.ndarray:
    return np.log(np.clip(softmax_np(logits), 1e-7, 1.0))


def _eval_nested_cv(
    oof_logits_list: list[np.ndarray],
    test_logits_list: list[np.ndarray],
    y_true: np.ndarray,
    folds: np.ndarray,
) -> list[dict[str, Any]]:
    """Evaluează 3 strategii calibrate prin Nested 5-Fold CV strict (fără overfitting)."""
    n_samples = len(y_true)
    n_classes = oof_logits_list[0].shape[1]
    unique_folds = sorted(np.unique(folds))

    nested_oof_probs = np.zeros((n_samples, n_classes), dtype=np.float64)
    nested_oof_logits = np.zeros((n_samples, n_classes), dtype=np.float64)
    nested_oof_meta = np.zeros((n_samples, n_classes), dtype=np.float64)

    for f in unique_folds:
        tr = folds != f
        va = folds == f

        tr_scaled_logits: list[np.ndarray] = []
        va_scaled_logits: list[np.ndarray] = []
        tr_probs: list[np.ndarray] = []
        va_probs: list[np.ndarray] = []

        for o in oof_logits_list:
            t_fold = _fit_temperature(o[tr], y_true[tr])
            tr_sc = o[tr] / t_fold
            va_sc = o[va] / t_fold
            tr_scaled_logits.append(tr_sc)
            va_scaled_logits.append(va_sc)
            tr_probs.append(softmax_np(tr_sc))
            va_probs.append(softmax_np(va_sc))

        # 1. Temp-Scaled SLSQP în spațiul probabilităților
        w_p = _fit_slsqp_probs(tr_probs, y_true[tr])
        nested_oof_probs[va] = np.tensordot(w_p, np.stack(va_probs, axis=0), axes=(0, 0))

        # 2. Temp-Scaled SLSQP în spațiul logiților (medie geometrică)
        w_l = _fit_slsqp_logits(tr_scaled_logits, y_true[tr])
        nested_oof_logits[va] = softmax_np(np.tensordot(w_l, np.stack(va_scaled_logits, axis=0), axes=(0, 0)))

        # 3. Meta-Stacking LogisticRegression L2 pe log-probabilități calibrate
        x_tr_meta = np.hstack([_log_probs_from_logits(x) for x in tr_scaled_logits])
        x_va_meta = np.hstack([_log_probs_from_logits(x) for x in va_scaled_logits])
        clf = LogisticRegression(C=0.1, max_iter=1000, random_state=42)
        clf.fit(x_tr_meta, y_true[tr])
        nested_oof_meta[va] = clf.predict_proba(x_va_meta)

    # Fit final pe toate cele 5 fold-uri pentru predicțiile de Test
    full_temps = [_fit_temperature(o, y_true) for o in oof_logits_list]
    full_oof_scaled = [o / t for o, t in zip(oof_logits_list, full_temps)]
    full_test_scaled = [te / t for te, t in zip(test_logits_list, full_temps)]
    full_oof_probs = [softmax_np(x) for x in full_oof_scaled]
    full_test_probs = [softmax_np(x) for x in full_test_scaled]

    w_prob_full = _fit_slsqp_probs(full_oof_probs, y_true)
    oof_p_full = np.tensordot(w_prob_full, np.stack(full_oof_probs, axis=0), axes=(0, 0))
    test_p_full = np.tensordot(w_prob_full, np.stack(full_test_probs, axis=0), axes=(0, 0))

    w_log_full = _fit_slsqp_logits(full_oof_scaled, y_true)
    oof_l_full = softmax_np(np.tensordot(w_log_full, np.stack(full_oof_scaled, axis=0), axes=(0, 0)))
    test_l_full = softmax_np(np.tensordot(w_log_full, np.stack(full_test_scaled, axis=0), axes=(0, 0)))

    x_full_meta = np.hstack([_log_probs_from_logits(x) for x in full_oof_scaled])
    x_test_meta = np.hstack([_log_probs_from_logits(x) for x in full_test_scaled])
    clf_full = LogisticRegression(C=0.1, max_iter=1000, random_state=42)
    clf_full.fit(x_full_meta, y_true)
    oof_meta_full = clf_full.predict_proba(x_full_meta)
    test_meta_full = clf_full.predict_proba(x_test_meta)

    results = [
        {
            "name": "TempScaled_SLSQP_Probs",
            "nested_acc": float(accuracy_score(y_true, np.argmax(nested_oof_probs, axis=1))),
            "nested_nll": float(log_loss(y_true, np.clip(nested_oof_probs, 1e-7, 1.0), labels=ALL_LABELS)),
            "full_acc": float(accuracy_score(y_true, np.argmax(oof_p_full, axis=1))),
            "full_nll": float(log_loss(y_true, np.clip(oof_p_full, 1e-7, 1.0), labels=ALL_LABELS)),
            "weights": w_prob_full,
            "temps": full_temps,
            "oof": oof_p_full,
            "test": test_p_full,
        },
        {
            "name": "TempScaled_SLSQP_Logits",
            "nested_acc": float(accuracy_score(y_true, np.argmax(nested_oof_logits, axis=1))),
            "nested_nll": float(log_loss(y_true, np.clip(nested_oof_logits, 1e-7, 1.0), labels=ALL_LABELS)),
            "full_acc": float(accuracy_score(y_true, np.argmax(oof_l_full, axis=1))),
            "full_nll": float(log_loss(y_true, np.clip(oof_l_full, 1e-7, 1.0), labels=ALL_LABELS)),
            "weights": w_log_full,
            "temps": full_temps,
            "oof": oof_l_full,
            "test": test_l_full,
        },
        {
            "name": "MetaStacking_LogReg_L2",
            "nested_acc": float(accuracy_score(y_true, np.argmax(nested_oof_meta, axis=1))),
            "nested_nll": float(log_loss(y_true, np.clip(nested_oof_meta, 1e-7, 1.0), labels=ALL_LABELS)),
            "full_acc": float(accuracy_score(y_true, np.argmax(oof_meta_full, axis=1))),
            "full_nll": float(log_loss(y_true, np.clip(oof_meta_full, 1e-7, 1.0), labels=ALL_LABELS)),
            "weights": None,
            "temps": full_temps,
            "oof": oof_meta_full,
            "test": test_meta_full,
        },
    ]
    return results


def main() -> None:
    seed_everything(42)
    preds_dir = PROJECT_ROOT / "preds"
    oof_files = sorted(preds_dir.glob("oof_*.npy"))

    if not oof_files:
        raise FileNotFoundError(
            f"Nu există niciun fișier 'oof_*.npy' în {preds_dir}!\n"
            "Rulați mai întâi cel puțin un model pe toate cele 5 fold-uri."
        )

    data_dir = find_data_dir()
    _, _, _, _, test_ids = load_npz_data(data_dir)
    sample_sub = data_dir / "sample_submission.csv"
    sample_sub_arg = sample_sub if sample_sub.exists() else None

    folds_path = find_folds_csv(data_dir)
    folds_df = pd.read_csv(folds_path)
    y_true = folds_df["label"].to_numpy()
    folds = folds_df["fold"].to_numpy()

    names: list[str] = []
    oof_logits: list[np.ndarray] = []
    test_logits: list[np.ndarray] = []
    input_types: list[str] = []

    for oof_path in oof_files:
        exp_name = oof_path.stem[len("oof_") :]
        test_path = preds_dir / f"test_{exp_name}.npy"
        if not test_path.exists():
            print(f"[SKIP] Lipsește {test_path.name} pentru {oof_path.name}")
            continue
        oof_raw = np.load(oof_path)
        test_raw = np.load(test_path)
        if len(oof_raw) != len(y_true) or len(test_raw) != len(test_ids):
            print(f"[SKIP] Dimensiuni invalide pentru {exp_name}: oof={oof_raw.shape}, test={test_raw.shape}")
            continue

        oof_log, oof_kind = ensure_logits(oof_raw)
        test_log, _ = ensure_logits(test_raw)
        names.append(exp_name)
        oof_logits.append(oof_log)
        test_logits.append(test_log)
        input_types.append(oof_kind)

    if not names:
        raise RuntimeError("Nu am găsit nicio pereche validă oof_<nume>.npy + test_<nume>.npy!")

    print("=" * 75)
    print(f"MODELE GĂSITE PENTRU ENSEMBLE ({len(names)}):")
    print("=" * 75)
    solo_accs: list[float] = []
    for name, oof_arr, kind in zip(names, oof_logits, input_types):
        acc = float(accuracy_score(y_true, np.argmax(oof_arr, axis=1)))
        solo_accs.append(acc)
        temp = _fit_temperature(oof_arr, y_true)
        cal_nll = float(log_loss(y_true, softmax_np(oof_arr / temp), labels=ALL_LABELS))
        print(
            f"  - {name:<28s} | OOF Acc: {acc:.5f} | best_T: {temp:.3f} | Calib NLL: {cal_nll:.5f} [{kind}]"
        )

    if len(names) >= 2:
        print("\nAcord între predicțiile modelelor (mai mic de 1.0 = diversitate mai mare):")
        hard_preds = [np.argmax(arr, axis=1) for arr in oof_logits]
        agree = np.zeros((len(names), len(names)))
        for i in range(len(names)):
            for j in range(len(names)):
                agree[i, j] = np.mean(hard_preds[i] == hard_preds[j])
        print(pd.DataFrame(agree, index=names, columns=names).round(4).to_string())

    all_results = _eval_nested_cv(oof_logits, test_logits, y_true, folds)

    print("\nComparație strategii (evaluate cu Nested 5-Fold CV strict):")
    for res in all_results:
        print(
            f"  * {res['name']:<24s} | Nested CV Acc: {res['nested_acc']:.5f} (NLL={res['nested_nll']:.5f}) "
            f"| Full OOF Acc: {res['full_acc']:.5f} (NLL={res['full_nll']:.5f})"
        )

    best_res = max(all_results, key=lambda r: (r["nested_acc"], -r["nested_nll"]))
    print(f"\n>>> STRATEGIA CÂȘTIGĂTOARE: {best_res['name']} (Nested CV Acc={best_res['nested_acc']:.5f})")
    if best_res["weights"] is not None:
        print("Ponderi finale (Temp-Scaled SLSQP):")
        for n, w, t in zip(names, best_res["weights"], best_res["temps"]):
            print(f"    {n:<28s}: weight={w:.4f} (T={t:.3f})")

    evaluate_and_report(y_true, best_res["oof"], title=f"ENSEMBLE FINAL ({best_res['name']})")

    cm = confusion_matrix(y_true, np.argmax(best_res["oof"], axis=1), labels=ALL_LABELS)
    errors = []
    for i in ALL_LABELS:
        for j in ALL_LABELS:
            if i != j and cm[i, j] > 0:
                errors.append((int(cm[i, j]), i, j))
    errors.sort(reverse=True)
    if errors:
        print("\nTop 5 confuzii rămase (real -> prezis):")
        for cnt, i, j in errors[:5]:
            print(f"  - {cnt:3d} imagini: [{i}] {CLASS_NAMES[i]} -> [{j}] {CLASS_NAMES[j]}")

    best_cv_path = PROJECT_ROOT / "submissions" / "submission_ensemble_best_cv.csv"
    legacy_path = PROJECT_ROOT / "submissions" / "submission_ensemble.csv"
    save_and_validate_submission(test_ids, best_res["test"], best_cv_path, sample_sub_arg)
    save_and_validate_submission(test_ids, best_res["test"], legacy_path, sample_sub_arg)

    # A doua submisie: Subset doar cu modelele de top (la <= 0.003 de cel mai bun model solo)
    best_solo_acc = max(solo_accs)
    top_idx = [i for i, acc in enumerate(solo_accs) if acc >= best_solo_acc - 0.003]
    if len(top_idx) >= 2 and set(top_idx) != set(range(len(names))):
        top_names = [names[i] for i in top_idx]
        top_oof = [oof_logits[i] for i in top_idx]
        top_test = [test_logits[i] for i in top_idx]
        top_results = _eval_nested_cv(top_oof, top_test, y_true, folds)
        top_probs_res = top_results[0]  # TempScaled_SLSQP_Probs

        print("\n" + "=" * 75)
        print(f"CANDIDAT #2 (Top High-Acc Subset: {', '.join(top_names)}):")
        print(
            f"  Nested CV Acc: {top_probs_res['nested_acc']:.5f} (NLL={top_probs_res['nested_nll']:.5f}) "
            f"| Full OOF Acc: {top_probs_res['full_acc']:.5f}"
        )
        for n, w, t in zip(top_names, top_probs_res["weights"], top_probs_res["temps"]):
            print(f"    {n:<28s}: weight={w:.4f} (T={t:.3f})")

        top_path = PROJECT_ROOT / "submissions" / "submission_ensemble_top_models.csv"
        save_and_validate_submission(test_ids, top_probs_res["test"], top_path, sample_sub_arg)

        df_best = pd.read_csv(best_cv_path)
        df_top = pd.read_csv(top_path)
        n_diff = int((df_best["label"] != df_top["label"]).sum())
        print(
            f"\nDiferență între cele 2 submisii finale: {n_diff}/{len(df_best)} predicții test diferite "
            f"({100.0 * n_diff / len(df_best):.2f}%)."
        )


if __name__ == "__main__":
    main()
