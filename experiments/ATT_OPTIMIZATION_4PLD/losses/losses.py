"""
losses.py — All loss functions for ATT optimization experiments.
"""

import numpy as np
import torch
import torch.nn as nn


# ── ATT interval boundaries (physical seconds) ──
ATT_BINS = torch.tensor([0.5, 1.0, 1.5, 2.0, 2.5, 3.0], dtype=torch.float32)

# ── Default ATT interval weights (A2) ──
# Raw: [2.0, 1.5, 1.0, 1.0, 1.5] → normalized to mean=1
_raw_w = torch.tensor([2.0, 1.5, 1.0, 1.0, 1.5], dtype=torch.float32)
ATT_WEIGHTS_NORMALIZED = _raw_w / _raw_w.mean()   # [1.6, 1.2, 0.8, 0.8, 1.2]


def att_interval_weights(att_phys: torch.Tensor, weights: torch.Tensor = None) -> torch.Tensor:
    """
    Given physical ATT values (N,), return per-sample loss weights.
    Boundaries: [0.5,1.0), [1.0,1.5), [1.5,2.0), [2.0,2.5), [2.5,3.0].
    """
    if weights is None:
        weights = ATT_WEIGHTS_NORMALIZED.to(att_phys.device)
    w = torch.ones_like(att_phys)
    bins = [(0.5, 1.0), (1.0, 1.5), (1.5, 2.0), (2.0, 2.5), (2.5, 3.0)]
    for i, (lo, hi) in enumerate(bins):
        mask = (att_phys >= lo) & (att_phys < hi)
        w[mask] = weights[i]
    return w


class NormalizedMSE(nn.Module):
    """Standard normalized MSE (baseline)."""
    def forward(self, pred_norm, y_norm, **kw):
        return ((pred_norm - y_norm) ** 2).mean()


class WeightedNormMSE(nn.Module):
    """ATT-stratified weighted normalized MSE (A2)."""
    def __init__(self, weights=None):
        super().__init__()
        self.weights = weights

    def forward(self, pred_norm, y_norm, att_phys=None, **kw):
        sq = (pred_norm - y_norm) ** 2
        if att_phys is None:
            return sq.mean()
        w = att_interval_weights(att_phys, self.weights).to(sq.device)
        return (sq.squeeze(-1) * w).mean()


class NormalizedHuber(nn.Module):
    """Huber loss on normalized output (B1). delta in normalized units."""
    def __init__(self, delta=0.04):
        super().__init__()
        self.delta = delta

    def forward(self, pred_norm, y_norm, **kw):
        diff = pred_norm - y_norm
        abs_diff = diff.abs()
        return torch.where(
            abs_diff <= self.delta,
            0.5 * diff ** 2,
            self.delta * (abs_diff - 0.5 * self.delta)
        ).mean()


class WeightedHuber(nn.Module):
    """ATT-weighted Huber loss (B2)."""
    def __init__(self, delta=0.04, weights=None):
        super().__init__()
        self.delta   = delta
        self.weights = weights

    def forward(self, pred_norm, y_norm, att_phys=None, **kw):
        diff     = pred_norm - y_norm
        abs_diff = diff.abs()
        huber = torch.where(
            abs_diff <= self.delta,
            0.5 * diff ** 2,
            self.delta * (abs_diff - 0.5 * self.delta)
        ).squeeze(-1)
        if att_phys is None:
            return huber.mean()
        w = att_interval_weights(att_phys, self.weights).to(huber.device)
        return (huber * w).mean()


class CombinedLoss(nn.Module):
    """alpha * WeightedMSE + (1-alpha) * WeightedHuber (B2)."""
    def __init__(self, alpha=0.7, delta=0.04, weights=None):
        super().__init__()
        self.alpha  = alpha
        self.wmse   = WeightedNormMSE(weights)
        self.whuber = WeightedHuber(delta, weights)

    def forward(self, pred_norm, y_norm, att_phys=None, **kw):
        l_mse   = self.wmse(pred_norm, y_norm, att_phys=att_phys)
        l_huber = self.whuber(pred_norm, y_norm, att_phys=att_phys)
        return self.alpha * l_mse + (1 - self.alpha) * l_huber


class MultiTaskLoss(nn.Module):
    """alpha * L_CBF + beta * L_ATT, both normalized MSE. (F1)"""
    def __init__(self, alpha=1.0, beta=1.0):
        super().__init__()
        self.alpha = alpha
        self.beta  = beta

    def forward(self, cbf_pred_norm, cbf_true_norm, att_pred_norm, att_true_norm, **kw):
        l_cbf = ((cbf_pred_norm - cbf_true_norm) ** 2).mean()
        l_att = ((att_pred_norm - att_true_norm) ** 2).mean()
        return self.alpha * l_cbf + self.beta * l_att, l_cbf.item(), l_att.item()

