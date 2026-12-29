"""
metrics.py — Evaluation metrics for ATT optimization experiments.
"""

import numpy as np


def lins_ccc(y_true, y_pred):
    """Lin's Concordance Correlation Coefficient."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    mu_t, mu_p   = y_true.mean(), y_pred.mean()
    var_t, var_p = y_true.var(),  y_pred.var()
    cov          = np.cov(y_true, y_pred, ddof=0)[0, 1]
    denom        = var_t + var_p + (mu_t - mu_p) ** 2
    return float(2.0 * cov / (denom + 1e-30))


def compute_metrics(y_true, y_pred):
    """Returns dict with RMSE, MAE, Bias, Lin_CCC, MSE."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    err    = y_pred - y_true
    mse    = float(np.mean(err ** 2))
    return {
        "MSE":      mse,
        "RMSE":     float(np.sqrt(mse)),
        "MAE":      float(np.mean(np.abs(err))),
        "Bias":     float(np.mean(err)),
        "Lin_CCC":  lins_ccc(y_true, y_pred),
        "N":        int(len(y_true)),
    }


def compute_interval_metrics(y_true_att, y_pred_att,
                              intervals=None):
    """Interval-wise ATT metrics."""
    if intervals is None:
        intervals = [(0.5, 1.0), (1.0, 1.5), (1.5, 2.0), (2.0, 2.5), (2.5, 3.0)]
    rows = []
    for lo, hi in intervals:
        mask = (y_true_att >= lo) & (y_true_att < hi)
        if mask.sum() == 0:
            continue
        m = compute_metrics(y_true_att[mask], y_pred_att[mask])
        m["ATT_lo"], m["ATT_hi"] = lo, hi
        rows.append(m)
    return rows


def compute_snr_metrics(y_true, y_pred, snr_arr, eval_snrs=(10, 15, 20)):
    """Per-SNR metrics."""
    rows = []
    for snr in eval_snrs:
        mask = np.abs(snr_arr - snr) < 0.5
        if mask.sum() == 0:
            continue
        m = compute_metrics(y_true[mask], y_pred[mask])
        m["SNR"] = snr
        rows.append(m)
    return rows


def att_improvement_pct(rmse_baseline, rmse_new):
    """Positive means improvement (reduction in RMSE)."""
    return 100.0 * (rmse_baseline - rmse_new) / (rmse_baseline + 1e-30)

