"""
metrics_utils.py

Single, shared implementation of RMSE / MSE / R^2 so every stage of the
pipeline (checkpoint sweep, before/after EnKF report) computes error the
same way instead of each script rolling its own slightly different formula.
"""

import numpy as np


def compute_all_metrics(pred, true):
    """pred, true: arrays of shape (T, N, 3). Returns per-frame arrays plus overall scalars."""
    pred = np.asarray(pred, dtype=np.float64)
    true = np.asarray(true, dtype=np.float64)
    assert pred.shape == true.shape, f"shape mismatch: {pred.shape} vs {true.shape}"

    T = pred.shape[0]
    mse_t = np.zeros(T)
    rmse_t = np.zeros(T)
    mae_t = np.zeros(T)
    r2_t = np.zeros(T)
    for t in range(T):
        err = pred[t] - true[t]
        mse_t[t] = np.mean(err ** 2)
        rmse_t[t] = np.sqrt(mse_t[t])
        mae_t[t] = np.mean(np.abs(err))
        ss_res = np.sum(err ** 2)
        ss_tot = np.sum((true[t] - true[t].mean(axis=0)) ** 2)
        r2_t[t] = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan

    overall_mse = float(np.mean((pred - true) ** 2))
    overall_rmse = float(np.sqrt(overall_mse))
    overall_mae = float(np.mean(np.abs(pred - true)))
    ss_res = float(np.sum((pred - true) ** 2))
    ss_tot = float(np.sum((true - true.mean(axis=(0, 1))) ** 2))
    overall_r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")

    return {
        "per_frame": {
            "mse": mse_t.tolist(),
            "rmse": rmse_t.tolist(),
            "mae": mae_t.tolist(),
            "r2": r2_t.tolist(),
        },
        "overall": {
            "mse": overall_mse,
            "rmse": overall_rmse,
            "mae": overall_mae,
            "r2": overall_r2,
        },
    }
