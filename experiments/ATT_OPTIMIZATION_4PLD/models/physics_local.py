"""
physics_local.py — Self-contained copy of the Buxton GKM and noise model.
Copied from experiments/physics.py to avoid importing from submitted files.
"""

import numpy as np

# ── Frozen physical constants ──
PLDS   = np.array([1.525, 2.025, 2.525, 3.025], dtype=np.float64)
TAU    = 1.8
T1T    = 1.2
T1A    = 1.66
ALPHA  = 0.85
BETA   = 0.75
LAMBDA_BL = 0.9
SCALE  = 100_000.0

CBF_MIN, CBF_MAX = 0.0,  100.0
ATT_MIN, ATT_MAX = 0.5,  3.0

# Reference point for noise calibration
_REF_CBF = 50.0
_REF_ATT = 1.6
_REF_PLD = 2.0


def cbf_to_f(cbf: np.ndarray) -> np.ndarray:
    """CBF [mL/(100g·min)] → perfusion rate f [s⁻¹]."""
    return np.asarray(cbf, dtype=np.float64) / (6000.0 * LAMBDA_BL)


def asl_signal(pld, tau_val, f_val, att_val) -> np.ndarray:
    """Buxton General Kinetic Model (pCASL)."""
    pld     = np.asarray(pld,     dtype=np.float64)
    att_val = np.asarray(att_val, dtype=np.float64)
    f_val   = np.asarray(f_val,   dtype=np.float64)
    t_delay = np.maximum(pld - att_val, 0.0)
    t_end   = np.maximum(tau_val + pld - att_val, 0.0)
    decay   = np.exp(-t_delay / T1T) - np.exp(-t_end / T1T)
    coeff   = 2.0 * ALPHA * BETA * T1T * (1.0 / LAMBDA_BL) * f_val * np.exp(-att_val / T1A)
    return coeff * decay


def compute_signals(cbf, att, plds=PLDS, tau=TAU) -> np.ndarray:
    """(N,D) clean ASL signals at SCALE."""
    cbf  = np.atleast_1d(cbf).reshape(-1, 1)
    att  = np.atleast_1d(att).reshape(-1, 1)
    plds = np.atleast_1d(plds).reshape(1, -1)
    f    = cbf_to_f(cbf)
    return (asl_signal(plds, tau, f, att) * SCALE)


# Reference signal amplitude for SNR calibration
_f_ref  = cbf_to_f(_REF_CBF)
SIG_REF = float(np.abs(asl_signal(_REF_PLD, TAU, _f_ref, _REF_ATT)) * SCALE)


def add_rician_noise(clean: np.ndarray, snr, rng: np.random.Generator) -> np.ndarray:
    """Dual-channel quadrature Rician magnitude noise. Returns (N,D) float32."""
    clean = np.asarray(clean, dtype=np.float64)
    N, D  = clean.shape
    snr_arr = np.full(N, snr, dtype=np.float64) if np.isscalar(snr) else np.asarray(snr, dtype=np.float64)
    sd  = np.where(np.isinf(snr_arr), 0.0, SIG_REF / snr_arr)[:, None]
    e1  = rng.normal(0.0, 1.0, (N, D)) * sd
    e2  = rng.normal(0.0, 1.0, (N, D)) * sd
    e3  = rng.normal(0.0, 1.0, (N, D)) * sd
    e4  = rng.normal(0.0, 1.0, (N, D)) * sd
    mc  = np.sqrt((clean + e1)**2 + e2**2)
    ml  = np.sqrt((clean + e3)**2 + e4**2)
    return (mc + ml).astype(np.float32)


# ── Jacobian for identifiability analysis ──
def jacobian_numerical(cbf_arr, att_arr, plds=PLDS, tau=TAU, h_cbf=0.1, h_att=1e-3):
    """
    Numerical Jacobian J[i,j] = dS_j/dtheta_i where theta=[CBF,ATT].
    Returns J: (N, 2, D), condition numbers: (N,), singular values: (N,2).
    """
    N = len(cbf_arr)
    D = len(plds)
    J = np.zeros((N, 2, D), dtype=np.float64)

    S_p_cbf = compute_signals(cbf_arr + h_cbf, att_arr, plds, tau)
    S_m_cbf = compute_signals(cbf_arr - h_cbf, att_arr, plds, tau)
    J[:, 0, :] = (S_p_cbf - S_m_cbf) / (2 * h_cbf)

    S_p_att = compute_signals(cbf_arr, att_arr + h_att, plds, tau)
    S_m_att = compute_signals(cbf_arr, att_arr - h_att, plds, tau)
    J[:, 1, :] = (S_p_att - S_m_att) / (2 * h_att)

    cond_nums = np.zeros(N)
    svals     = np.zeros((N, 2))
    for i in range(N):
        sv = np.linalg.svd(J[i], compute_uv=False)   # shape (2,)
        svals[i]    = sv
        cond_nums[i] = sv[0] / (sv[-1] + 1e-30)
    return J, cond_nums, svals

