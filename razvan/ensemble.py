import glob
import os

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar

import config


def normalize_weights(raw_w: np.ndarray) -> np.ndarray:
    """Project raw weights onto the probability simplex (non-negative, sum to 1)."""
    w = np.clip(np.asarray(raw_w, dtype=np.float64), 0.0, None)
    total = float(w.sum())
    if total > 0.0:
        return w / total
    return np.ones_like(w, dtype=np.float64) / len(w)


def apply_temperature(probs: np.ndarray, temp: float) -> np.ndarray:
    """Calibrate probabilities via temperature scaling: softmax(log(p) / T)."""
    log_p = np.log(np.clip(probs, 1e-12, 1.0)) / temp
    log_p -= log_p.max(axis=1, keepdims=True)
    exp_p = np.exp(log_p)
    return exp_p / exp_p.sum(axis=1, keepdims=True)


def fit_temperature(probs: np.ndarray, y: np.ndarray) -> float:
    """Find scalar temperature T minimizing multiclass NLL for a single model."""
    log_p = np.log(np.clip(probs, 1e-12, 1.0))
    rows = np.arange(len(y))

    def nll(t: float) -> float:
        scaled = log_p / t
        scaled -= scaled.max(axis=1, keepdims=True)
        lse = np.log(np.exp(scaled).sum(axis=1))
        return -float((scaled[rows, y] - lse).mean())

    res = minimize_scalar(nll, bounds=(0.15, 5.0), method="bounded")
    return float(res.x)


def multiclass_log_loss(probs: np.ndarray, y: np.ndarray) -> float:
    """Compute clipped multiclass cross-entropy loss."""
    p_true = np.clip(probs[np.arange(len(y)), y], 1e-12, 1.0)
    return -float(np.log(p_true).mean())


def blend_log_probs(weights: np.ndarray, stack: np.ndarray) -> np.ndarray:
    """Geometric-mean (log-probability) weighted ensemble."""
    log_stack = np.log(np.clip(stack, 1e-12, 1.0))
    blended_logits = np.tensordot(weights, log_stack, axes=(0, 0))
    blended_logits -= blended_logits.max(axis=1, keepdims=True)
    exp_l = np.exp(blended_logits)
    return exp_l / exp_l.sum(axis=1, keepdims=True)


def fit_convex_slsqp_weights(cal_oof: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Minimize multiclass log-loss over the probability simplex using exact SLSQP."""
    k = cal_oof.shape[0]
    p_true = np.clip(cal_oof[:, np.arange(len(y)), y], 1e-12, 1.0)

    def loss_and_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
        mix = np.clip(w @ p_true, 1e-12, 1.0)
        loss = -float(np.log(mix).mean())
        grad = -(p_true / mix).mean(axis=1)
        return loss, grad

    x0 = np.ones(k, dtype=np.float64) / k
    res = minimize(
        loss_and_grad,
        x0=x0,
        method="SLSQP",
        jac=True,
        bounds=[(0.0, 1.0)] * k,
        constraints={
            "type": "eq",
            "fun": lambda w: float(np.sum(w) - 1.0),
            "jac": lambda w: np.ones(k, dtype=np.float64),
        },
        options={"maxiter": 500, "ftol": 1e-9},
    )
    return normalize_weights(res.x)


def ensure_probabilities(arr: np.ndarray) -> np.ndarray:
    """Convert logits to probabilities via softmax if rows are not already probabilities."""
    arr = np.asarray(arr, dtype=np.float64)
    row_sums = arr.sum(axis=1)
    if arr.min() < -1e-4 or not np.allclose(row_sums, 1.0, atol=1e-2):
        shifted = arr - arr.max(axis=1, keepdims=True)
        exp_arr = np.exp(shifted)
        return exp_arr / exp_arr.sum(axis=1, keepdims=True)
    return arr


def discover_model_pairs(out_dir: str, inv_sort_idx: np.ndarray) -> tuple[list[str], list[np.ndarray], list[np.ndarray]]:
    """Discover both `{name}_oof.npy/{name}_test.npy` and Kaggle `oof_probs_{name}.npy/test_probs_{name}.npy`."""
    model_names: list[str] = []
    oof_list: list[np.ndarray] = []
    test_list: list[np.ndarray] = []

    for oof_path in sorted(glob.glob(os.path.join(out_dir, "*_oof.npy"))):
        prefix = oof_path[:-len("_oof.npy")]
        test_path = f"{prefix}_test.npy"
        if not os.path.exists(test_path):
            print(f"Skipping {oof_path}: matching {test_path} not found.")
            continue
        model_names.append(os.path.basename(prefix))
        oof_list.append(ensure_probabilities(np.load(oof_path)))
        test_list.append(ensure_probabilities(np.load(test_path)))

    for oof_path in sorted(glob.glob(os.path.join(out_dir, "oof_probs_*.npy"))):
        exp_name = os.path.basename(oof_path)[len("oof_probs_"):-len(".npy")]
        test_path = os.path.join(out_dir, f"test_probs_{exp_name}.npy")
        if not os.path.exists(test_path):
            print(f"Skipping {oof_path}: matching {test_path} not found.")
            continue
        model_names.append(exp_name)
        oof_list.append(ensure_probabilities(np.load(oof_path)))
        # Kaggle scripts save test_probs sorted by test_ids; align back to raw test.npz order.
        test_list.append(ensure_probabilities(np.load(test_path))[inv_sort_idx])

    for oof_path in sorted(glob.glob(os.path.join(out_dir, "oof_*.npy"))):
        base = os.path.basename(oof_path)
        if base.startswith(("oof_probs_", "oof_logits_")):
            continue
        exp_name = base[len("oof_"):-len(".npy")]
        test_path = os.path.join(out_dir, f"test_{exp_name}.npy")
        if not os.path.exists(test_path):
            print(f"Skipping {oof_path}: matching {test_path} not found.")
            continue
        raw_oof = np.load(oof_path)
        if np.any(np.abs(raw_oof).sum(axis=1) < 1e-8):
            print(f"Skipping {exp_name}: incomplete OOF (contains zero rows / missing folds).")
            continue
        model_names.append(exp_name)
        oof_list.append(ensure_probabilities(raw_oof))
        test_list.append(ensure_probabilities(np.load(test_path)))

    return model_names, oof_list, test_list


def main() -> None:
    folds_df = pd.read_csv(os.path.join(config.OUT_DIR, "folds.csv"))
    y_true = folds_df["label"].values.astype(np.int64)
    folds = folds_df["fold"].values.astype(np.int64)

    with np.load(os.path.join(config.DATA_DIR, "test.npz")) as te:
        test_ids = np.asarray(te["ids"]).reshape(-1)

    sort_idx = np.argsort(test_ids)
    inv_sort_idx = np.empty_like(sort_idx)
    inv_sort_idx[sort_idx] = np.arange(len(sort_idx))

    model_names, oof_list, test_list = discover_model_pairs(config.OUT_DIR, inv_sort_idx)

    if not model_names:
        raise FileNotFoundError(
            f"No matching (*_oof.npy / *_test.npy) or (oof_probs_*.npy / test_probs_*.npy) pairs found in {config.OUT_DIR}/"
        )

    oof_stack = np.stack(oof_list, axis=0)
    test_stack = np.stack(test_list, axis=0)

    if oof_stack.shape[1] != len(y_true) or oof_stack.shape[2] != config.NUM_CLASSES:
        raise ValueError(
            f"OOF shape {oof_stack.shape} does not match ({len(model_names)}, {len(y_true)}, {config.NUM_CLASSES})."
        )
    if test_stack.shape[1] != len(test_ids) or test_stack.shape[2] != config.NUM_CLASSES:
        raise ValueError(
            f"Test shape {test_stack.shape} does not match ({len(model_names)}, {len(test_ids)}, {config.NUM_CLASSES})."
        )

    k = len(model_names)
    if k >= 2:
        test_preds = test_stack.argmax(axis=2)
        print("Test-set pairwise agreement check (must be ~97-99%):")
        min_pair = (1.0, "", "")
        for i in range(k):
            agreements = [float((test_preds[i] == test_preds[j]).mean()) for j in range(k) if j != i]
            min_a, mean_a = min(agreements), float(np.mean(agreements))
            flag = "  <-- WARNING: MISALIGNED TEST IDS!" if min_a < 0.90 else ""
            print(f"  {model_names[i]:<26} min={min_a:.4f} | avg={mean_a:.4f}{flag}")
            for j in range(i + 1, k):
                a_ij = float((test_preds[i] == test_preds[j]).mean())
                if a_ij < min_pair[0]:
                    min_pair = (a_ij, model_names[i], model_names[j])
        if min_pair[0] < 0.90:
            raise ValueError(
                f"Test alignment check FAILED: {min_pair[1]} vs {min_pair[2]} agreement is {min_pair[0]:.4f} (<0.90)."
            )
        print()

    print("Single-model OOF performance (before & after Temperature Scaling):")
    full_temps = np.ones(k, dtype=np.float64)
    for m, (name, oof) in enumerate(zip(model_names, oof_stack)):
        acc = float((oof.argmax(axis=1) == y_true).mean())
        raw_ll = multiclass_log_loss(oof, y_true)
        t_m = fit_temperature(oof, y_true)
        full_temps[m] = t_m
        cal_ll = multiclass_log_loss(apply_temperature(oof, t_m), y_true)
        print(f"  {name:<26} acc={acc:.5f} | raw_ll={raw_ll:.4f} -> cal_ll={cal_ll:.4f} (T={t_m:.3f})")

    if k == 1:
        best_w = np.array([1.0], dtype=np.float64)
        best_temps = full_temps
        best_mode = "prob"
        best_acc = float((oof_stack[0].argmax(axis=1) == y_true).mean())
        eq_acc = best_acc
        nested_prob_acc = best_acc
        nested_log_acc = best_acc
    else:
        uniform_w = np.ones(k, dtype=np.float64) / k
        cal_full_oof = np.stack([apply_temperature(oof_stack[m], full_temps[m]) for m in range(k)], axis=0)
        eq_acc = float((np.tensordot(uniform_w, cal_full_oof, axes=(0, 0)).argmax(axis=1) == y_true).mean())

        nested_prob_oof = np.zeros((len(y_true), config.NUM_CLASSES), dtype=np.float64)
        nested_log_oof = np.zeros((len(y_true), config.NUM_CLASSES), dtype=np.float64)
        fold_weights = []
        fold_temps = []

        for f in range(config.NUM_FOLDS):
            tr_mask = folds != f
            va_mask = folds == f

            temps_f = np.array([fit_temperature(oof_stack[m, tr_mask], y_true[tr_mask]) for m in range(k)])
            cal_tr = np.stack([apply_temperature(oof_stack[m, tr_mask], temps_f[m]) for m in range(k)], axis=0)
            cal_va = np.stack([apply_temperature(oof_stack[m, va_mask], temps_f[m]) for m in range(k)], axis=0)

            w_f = fit_convex_slsqp_weights(cal_tr, y_true[tr_mask])
            fold_weights.append(w_f)
            fold_temps.append(temps_f)

            nested_prob_oof[va_mask] = np.tensordot(w_f, cal_va, axes=(0, 0))
            nested_log_oof[va_mask] = blend_log_probs(w_f, cal_va)

        nested_prob_acc = float((nested_prob_oof.argmax(axis=1) == y_true).mean())
        nested_prob_ll = multiclass_log_loss(nested_prob_oof, y_true)
        nested_log_acc = float((nested_log_oof.argmax(axis=1) == y_true).mean())
        nested_log_ll = multiclass_log_loss(nested_log_oof, y_true)

        best_w = normalize_weights(np.mean(fold_weights, axis=0))
        best_temps = np.mean(fold_temps, axis=0)

        if (nested_log_acc, -nested_log_ll) > (nested_prob_acc, -nested_prob_ll):
            best_mode = "log_prob"
            best_acc = nested_log_acc
        else:
            best_mode = "prob"
            best_acc = nested_prob_acc

    print(f"\nEqual-weight calibrated OOF accuracy:      {eq_acc:.5f}")
    print(f"Nested 5-Fold CV accuracy (prob blend):    {nested_prob_acc:.5f}")
    print(f"Nested 5-Fold CV accuracy (log-prob):      {nested_log_acc:.5f}")
    print(f"Selected mode: {best_mode} ({best_acc:.5f})")
    print("Optimized blending weights (Temp-Scaled Nested CV SLSQP):")
    for name, weight, temp in zip(model_names, best_w, best_temps):
        print(f"  {name:<26} weight={weight:.4f} (T={temp:.3f})")

    cal_test_stack = np.stack([apply_temperature(test_stack[m], best_temps[m]) for m in range(k)], axis=0)
    if best_mode == "log_prob":
        ens_test = blend_log_probs(best_w, cal_test_stack)
    else:
        ens_test = np.tensordot(best_w, cal_test_stack, axes=(0, 0))

    sub_path = os.path.join(config.OUT_DIR, "sub_ensemble.csv")
    pd.DataFrame({
        "id": test_ids,
        "label": ens_test.argmax(axis=1).astype(np.int64),
    }).to_csv(sub_path, index=False)
    print(f"Saved {sub_path}")

    eq_w = np.ones(k, dtype=np.float64) / k
    eq_test = np.tensordot(eq_w, cal_test_stack, axes=(0, 0))
    eq_sub_path = os.path.join(config.OUT_DIR, "sub_ensemble_equal.csv")
    pd.DataFrame({
        "id": test_ids,
        "label": eq_test.argmax(axis=1).astype(np.int64),
    }).to_csv(eq_sub_path, index=False)
    print(f"Saved {eq_sub_path} (conservative equal-weight calibrated blend)")


if __name__ == "__main__":
    main()
