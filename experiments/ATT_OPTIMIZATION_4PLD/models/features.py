"""
features.py — Temporal feature engineering for experiments C0-C3.
"""

import numpy as np
import torch

EPS = 1e-8   # safe denominator for ratios


# ─── NumPy versions (used during data preparation) ───────────────

def make_features_C0(X: np.ndarray) -> np.ndarray:
    """C0: raw 4 signals. Returns (N,4)."""
    return X.astype(np.float32)


def make_features_C1(X: np.ndarray) -> np.ndarray:
    """C1: [S1..S4, S2-S1, S3-S2, S4-S3]. Returns (N,7)."""
    diffs = np.diff(X, axis=1)          # (N,3)
    return np.concatenate([X, diffs], axis=1).astype(np.float32)


def make_features_C2(X: np.ndarray) -> np.ndarray:
    """C2: C1 + adjacent ratios. Returns (N,10)."""
    diffs  = np.diff(X, axis=1)         # (N,3)
    ratios = X[:, 1:] / (X[:, :-1] + EPS)   # (N,3)
    return np.concatenate([X, diffs, ratios], axis=1).astype(np.float32)


def make_features_C3(X: np.ndarray) -> np.ndarray:
    """
    C3: [S1..S4, S2-S1..S4-S3, ratios, log(S+eps), mean_log, log_range].
    Returns (N,15): 4+3+3+4+1=15.
    """
    diffs    = np.diff(X, axis=1)
    ratios   = X[:, 1:] / (X[:, :-1] + EPS)
    log_s    = np.log(np.abs(X) + EPS)
    mean_log = log_s.mean(axis=1, keepdims=True)
    log_rng  = (log_s.max(axis=1, keepdims=True) - log_s.min(axis=1, keepdims=True))
    return np.concatenate([X, diffs, ratios, log_s, mean_log, log_rng], axis=1).astype(np.float32)


FEATURE_SETS = {
    "C0": (make_features_C0, 4),
    "C1": (make_features_C1, 7),
    "C2": (make_features_C2, 10),
    "C3": (make_features_C3, 15),
}


def standardize(X_tr, X_val, X_test):
    """Fit mean/std on training, apply to all splits."""
    mean = X_tr.mean(axis=0, keepdims=True).astype(np.float32)
    std  = X_tr.std(axis=0, keepdims=True).astype(np.float32) + 1e-8
    return (X_tr - mean) / std, (X_val - mean) / std, (X_test - mean) / std, mean, std

