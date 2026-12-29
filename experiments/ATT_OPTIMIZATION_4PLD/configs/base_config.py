"""
base_config.py — Frozen physics and training protocol.
All values extracted directly from experiments/physics.py and submited h-delm/scripts/source_dnn_g.py
DO NOT MODIFY THESE VALUES.
"""

import numpy as np
import os

# ── Physics (frozen, verified against experiments/physics.py) ──
PLDS   = np.array([1.525, 2.025, 2.525, 3.025], dtype=np.float64)
TAU    = 1.8       # seconds — labeling duration
T1T    = 1.2       # seconds — tissue T1
T1A    = 1.66      # seconds — blood T1
ALPHA  = 0.85      # inversion efficiency
BETA   = 0.75      # transit attenuation
LAMBDA = 0.9       # blood-brain partition coefficient mL/g
SCALE  = 100_000.0 # global signal scale factor

# ── Physiological bounds ──
CBF_MIN, CBF_MAX = 0.0, 100.0   # mL/100g/min
ATT_MIN, ATT_MAX = 0.5, 3.0    # seconds

# ── Reference signal for noise calibration (matches physics.py) ──
REF_CBF = 50.0
REF_ATT = 1.6
REF_PLD = 2.0

# ── Training protocol (frozen, matches submitted results) ──
LR            = 1e-3
BATCH_SIZE    = 512
MAX_EPOCHS    = 200
PATIENCE      = 10
GRAD_CLIP     = 1.0

# ── Dataset sizes ──
N_TRAIN   = 1_000_000
N_VAL     = 100_000
N_TEST    = 30_000        # 10k per SNR @ 10, 15, 20

# ── SNR for training (full range) ──
SNR_TRAIN_MIN = 5.0
SNR_TRAIN_MAX = 100.0

# ── Eval SNRs ──
EVAL_SNRS = [10.0, 15.0, 20.0]

# ── Seeds ──
PILOT_SEEDS  = [42, 123, 2026]
FULL_SEEDS   = [42, 123, 456, 789, 2026]

# ── DNN-G architecture (baseline, verified from source_dnn_g.py) ──
DNN_INPUT_DIM      = 4
DNN_N_HIDDEN       = 4
DNN_N_NEURONS      = 64

# ── ATT interval definitions ──
ATT_INTERVALS = [(0.5, 1.0), (1.0, 1.5), (1.5, 2.0), (2.0, 2.5), (2.5, 3.0)]

# ── Paths ──
EXPERIMENT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO_ROOT      = os.path.dirname(EXPERIMENT_DIR)
SUBMITTED_DIR  = os.path.join(REPO_ROOT, "submited h-delm")
MANIFEST_PATH  = os.path.join(REPO_ROOT, "submited_hdelm_sha256_manifest.json")

