"""
data_generator.py — Dataset generation for ATT optimization experiments.
All data is generated fresh from the Buxton model.
Supports: uniform sampling, ATT-stratified sampling.
"""

import numpy as np
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.physics_local import (
    PLDS, TAU, CBF_MIN, CBF_MAX, ATT_MIN, ATT_MAX,
    compute_signals, add_rician_noise
)

# SNR distribution (matching original broad training distribution)
_SNR_POOL = np.array([5.0, 8.0, 10.0, 12.0, 15.0, 20.0, 30.0, 50.0, 100.0, 200.0, 500.0])


def _snr_sample(rng, n):
    return rng.choice(_SNR_POOL, size=n)


def generate_dataset(n_samples: int, seed: int, snr_mode="pool",
                     snr_fixed=None, att_stratified=False,
                     att_proportions=None, chunk_size=200_000):
    """
    Generate (X, Y_phys, snr) arrays.
    att_stratified: if True, sample ATT according to att_proportions dict.
    att_proportions: {(lo,hi): fraction} e.g. {(0.5,1.0):0.25,...}
    """
    rng = np.random.default_rng(seed)
    X_parts, Y_parts, snr_parts = [], [], []

    remaining = n_samples
    while remaining > 0:
        n = min(chunk_size, remaining)
        cbf = rng.uniform(CBF_MIN, CBF_MAX, n).astype(np.float64)

        if att_stratified and att_proportions is not None:
            att = _sample_stratified_att(rng, n, att_proportions)
        else:
            att = rng.uniform(ATT_MIN, ATT_MAX, n).astype(np.float64)

        if snr_mode == "fixed" and snr_fixed is not None:
            snr = np.full(n, snr_fixed, dtype=np.float64)
        elif snr_mode == "eval":  # uniform over [10,20] as per calibration
            snr = rng.uniform(10.0, 20.0, n).astype(np.float64)
        else:
            snr = _snr_sample(rng, n).astype(np.float64)

        clean = compute_signals(cbf, att)
        X     = add_rician_noise(clean, snr, rng)
        Y     = np.stack([cbf, att], axis=1).astype(np.float32)

        X_parts.append(X); Y_parts.append(Y); snr_parts.append(snr)
        remaining -= n

    return (np.concatenate(X_parts),
            np.concatenate(Y_parts),
            np.concatenate(snr_parts))


def _sample_stratified_att(rng, n, proportions):
    """Sample ATT from stratified intervals."""
    intervals = list(proportions.keys())
    fracs     = np.array([proportions[k] for k in intervals], dtype=np.float64)
    fracs    /= fracs.sum()   # ensure sums to 1

    counts = (fracs * n).astype(int)
    counts[-1] += n - counts.sum()   # fix rounding

    att_parts = []
    for (lo, hi), cnt in zip(intervals, counts):
        att_parts.append(rng.uniform(lo, hi, cnt).astype(np.float64))
    att = np.concatenate(att_parts)
    rng.shuffle(att)
    return att


# ATT proportions for A1 experiment
ATT_PROPORTIONS_A1 = {
    (0.5, 1.0): 0.25,
    (1.0, 1.5): 0.25,
    (1.5, 2.0): 0.20,
    (2.0, 2.5): 0.15,
    (2.5, 3.0): 0.15,
}


def compute_normalization(X_tr: np.ndarray):
    """Compute mean/std for input normalization from training data (chunked)."""
    X_f64  = X_tr.astype(np.float64)
    X_mean = X_f64.mean(axis=0).astype(np.float32)
    X_std  = X_f64.std(axis=0).astype(np.float32) + 1e-8
    return X_mean, X_std


def normalize(X, X_mean, X_std):
    return ((X.astype(np.float64) - X_mean) / X_std).astype(np.float32)


def make_test_dataset(seed=2026, n_per_snr=10000):
    """
    Generate fixed 30k test dataset: 10k each at SNR 10, 15, 20.
    Uniform ATT and CBF sampling (natural distribution).
    """
    rng = np.random.default_rng(seed)
    X_parts, Y_parts, snr_parts = [], [], []
    for snr_val in [10.0, 15.0, 20.0]:
        cbf = rng.uniform(CBF_MIN, CBF_MAX, n_per_snr).astype(np.float64)
        att = rng.uniform(ATT_MIN, ATT_MAX, n_per_snr).astype(np.float64)
        snr = np.full(n_per_snr, snr_val, dtype=np.float64)
        clean = compute_signals(cbf, att)
        X     = add_rician_noise(clean, snr, rng)
        Y     = np.stack([cbf, att], axis=1).astype(np.float32)
        X_parts.append(X); Y_parts.append(Y); snr_parts.append(snr)

    return (np.concatenate(X_parts),
            np.concatenate(Y_parts),
            np.concatenate(snr_parts))

