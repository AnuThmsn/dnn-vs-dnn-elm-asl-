"""
run_experiments.py ? Master execution driver for ATT Optimization 4-PLD experiments.

Runs sequentially:
  B0: Reproduced DNN-G baseline
  A1: ATT-stratified training data
  A2: ATT-weighted MSE
  B1: Huber loss
  B2: Combined loss (alpha sweep)
  C1-C3: Temporal feature engineering
  D1: Dual-branch ATT network
  E1: Physics-informed (identifiability analysis only ? full E1 deferred)
  F1: Multi-task (alpha sweep)

Usage:
  cd "d:\\dnn vs dnn elm"
  python experiments/ATT_OPTIMIZATION_4PLD/run_experiments.py [--exp B0] [--seeds pilot]
"""

import os, sys, json, time, copy, argparse
import numpy as np
import pandas as pd
import torch

# ?? Paths ??????????????????????????????????????????????????????
EXP_DIR  = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.dirname(os.path.dirname(EXP_DIR))
sys.path.insert(0, EXP_DIR)
sys.path.insert(0, REPO_DIR)

from configs.base_config import (
    CBF_MIN, CBF_MAX, ATT_MIN, ATT_MAX,
    PILOT_SEEDS, FULL_SEEDS, EVAL_SNRS, ATT_INTERVALS,
    LR, BATCH_SIZE, MAX_EPOCHS, PATIENCE, GRAD_CLIP,
    N_TRAIN, N_VAL, N_TEST
)
from models.physics_local import PLDS, TAU, compute_signals, add_rician_noise
from models.dnn_models import DNN_G, DNN_Extended, DualBranchATT, MultiTaskDNN, device
from models.features import (make_features_C0, make_features_C1,
                               make_features_C2, make_features_C3,
                               standardize, FEATURE_SETS)
from losses.losses import (NormalizedMSE, WeightedNormMSE, NormalizedHuber,
                            WeightedHuber, CombinedLoss, MultiTaskLoss)
from training.data_generator import (generate_dataset, compute_normalization,
                                      normalize, make_test_dataset, ATT_PROPORTIONS_A1)
from training.trainer import (train_standard, train_dual_branch, train_multitask)
from evaluation.metrics import (compute_metrics, compute_interval_metrics,
                                  compute_snr_metrics, att_improvement_pct)

# ?? Directories ?????????????????????????????????????????????????
CKPT_DIR    = os.path.join(EXP_DIR, "checkpoints")
RESULTS_DIR = os.path.join(EXP_DIR, "results")
LOGS_DIR    = os.path.join(EXP_DIR, "logs")
DATA_DIR    = os.path.join(EXP_DIR, "data")
for d in [CKPT_DIR, RESULTS_DIR, LOGS_DIR, DATA_DIR]:
    os.makedirs(d, exist_ok=True)

LOG_FILE = os.path.join(LOGS_DIR, "experiment_run.log")


def log(msg, also_print=True):
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(msg + "\n")
    if also_print:
        try:
            print(msg, flush=True)
        except UnicodeEncodeError:
            print(msg.encode("ascii", errors="replace").decode("ascii"), flush=True)


# ?? Shared cached datasets ???????????????????????????????????????
_CACHE = {}


def get_datasets(seed=42, n_train=N_TRAIN, n_val=N_VAL,
                 att_stratified=False, cache_key=None):
    """Return (X_tr, Y_tr, snr_tr, X_val, Y_val, snr_val, X_test, Y_test, snr_test, X_mean, X_std)."""
    if cache_key and cache_key in _CACHE:
        return _CACHE[cache_key]

    log(f"  Generating training data N={n_train:,} seed={seed} stratified={att_stratified}...")
    X_tr, Y_tr, snr_tr = generate_dataset(n_train, seed=seed,
                                           att_stratified=att_stratified,
                                           att_proportions=ATT_PROPORTIONS_A1 if att_stratified else None)

    log(f"  Generating validation data N={n_val:,} seed={seed+1000}...")
    X_val, Y_val, snr_val = generate_dataset(n_val, seed=seed + 1000)

    log("  Generating/loading test dataset (30k fixed)...")
    test_cache = os.path.join(DATA_DIR, f"test_30k_seed2026.npz")
    if os.path.exists(test_cache):
        td = np.load(test_cache)
        X_test, Y_test, snr_test = td["X"], td["Y"], td["snr"]
    else:
        X_test, Y_test, snr_test = make_test_dataset(seed=2026, n_per_snr=10000)
        np.savez_compressed(test_cache, X=X_test, Y=Y_test, snr=snr_test)
        log(f"  Saved test dataset to {test_cache}")

    X_mean, X_std = compute_normalization(X_tr)
    result = (X_tr, Y_tr, snr_tr, X_val, Y_val, snr_val,
               X_test, Y_test, snr_test, X_mean, X_std)
    if cache_key:
        _CACHE[cache_key] = result
    return result


def normalize_split(X_tr, X_val, X_test, X_mean, X_std):
    return (normalize(X_tr, X_mean, X_std),
            normalize(X_val, X_mean, X_std),
            normalize(X_test, X_mean, X_std))


def eval_model(net, X_test_n, Y_test, snr_test, name, extra=None):
    """Evaluate a single-output DNN_G model on test set. extra: dict for dual-branch."""
    if extra and "dual" in extra:
        att_pred = net.predict_physical(X_test_n, extra["X_feat_test_n"])
        cbf_pred = extra["cbf_model"].predict_physical(X_test_n)
    else:
        att_pred = net.predict_physical(X_test_n)
        if extra and "cbf_model" in extra:
            cbf_pred = extra["cbf_model"].predict_physical(X_test_n)
        else:
            cbf_pred = None

    cbf_true = Y_test[:, 0]
    att_true = Y_test[:, 1]

    att_m  = compute_metrics(att_true, att_pred)
    att_iv = compute_interval_metrics(att_true, att_pred, ATT_INTERVALS)
    att_snr = compute_snr_metrics(att_true, att_pred, snr_test, EVAL_SNRS)

    result = {"name": name, "ATT": att_m, "ATT_intervals": att_iv, "ATT_SNR": att_snr}

    if cbf_pred is not None:
        cbf_m  = compute_metrics(cbf_true, cbf_pred)
        cbf_snr = compute_snr_metrics(cbf_true, cbf_pred, snr_test, EVAL_SNRS)
        result["CBF"] = cbf_m
        result["CBF_SNR"] = cbf_snr

    return result, att_pred, cbf_pred


def eval_multitask(net, X_test_n, Y_test, snr_test, name):
    cbf_pred, att_pred = net.predict_physical(X_test_n)
    cbf_true = Y_test[:, 0]
    att_true = Y_test[:, 1]
    att_m  = compute_metrics(att_true, att_pred)
    att_iv = compute_interval_metrics(att_true, att_pred, ATT_INTERVALS)
    att_snr = compute_snr_metrics(att_true, att_pred, snr_test, EVAL_SNRS)
    cbf_m  = compute_metrics(cbf_true, cbf_pred)
    cbf_snr = compute_snr_metrics(cbf_true, cbf_pred, snr_test, EVAL_SNRS)
    result = {"name": name, "ATT": att_m, "ATT_intervals": att_iv,
               "ATT_SNR": att_snr, "CBF": cbf_m, "CBF_SNR": cbf_snr}
    return result, att_pred, cbf_pred


def run_one(net_factory, train_fn, train_kwargs, eval_fn_args,
            exp_id, seed, ckpt_suffix=""):
    """Run a single seed trial, save checkpoint and return results."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    net = net_factory()
    net, history, elapsed, best_val = train_fn(net, **train_kwargs)
    ckpt_path = os.path.join(CKPT_DIR, f"{exp_id}_seed{seed}{ckpt_suffix}_att.pth")
    torch.save(net.state_dict(), ckpt_path)
    result = eval_fn_args["fn"](net, **{k: v for k, v in eval_fn_args.items() if k != "fn"})
    return result, history, elapsed


# ???????????????????????????????????????????????????????????????
#  EXPERIMENT IMPLEMENTATIONS
# ???????????????????????????????????????????????????????????????

def run_B0(seeds, data_cache_key="uniform"):
    """B0: Reproduced DNN-G baseline. Trains BOTH CBF and ATT separately."""
    log("\n" + "="*70)
    log("EXPERIMENT B0 ? Reproduced DNN-G Baseline")
    log("="*70)
    results = []
    for seed in seeds:
        log(f"\n  [B0] Seed {seed}")
        (X_tr, Y_tr, snr_tr, X_val, Y_val, snr_val,
         X_test, Y_test, snr_test, X_mean, X_std) = get_datasets(seed=seed, cache_key=data_cache_key)
        X_tr_n, X_val_n, X_test_n = normalize_split(X_tr, X_val, X_test, X_mean, X_std)

        # Train CBF
        log(f"  Training CBF network...")
        cbf_net = DNN_G(input_dim=4, y_min=CBF_MIN, y_max=CBF_MAX).to(device)
        loss_fn = NormalizedMSE()
        cbf_net, cbf_hist, cbf_t, _ = train_standard(
            cbf_net, X_tr_n, Y_tr[:, 0], X_val_n, Y_val[:, 0],
            loss_fn=loss_fn, y_min=CBF_MIN, y_max=CBF_MAX,
            batch_size=BATCH_SIZE, max_epochs=MAX_EPOCHS, patience=PATIENCE,
            lr=LR, grad_clip=GRAD_CLIP, log_prefix=f"  [B0-CBF s{seed}] ")
        torch.save(cbf_net.state_dict(), os.path.join(CKPT_DIR, f"B0_seed{seed}_cbf.pth"))

        # Train ATT
        log(f"  Training ATT network...")
        att_net = DNN_G(input_dim=4, y_min=ATT_MIN, y_max=ATT_MAX).to(device)
        att_net, att_hist, att_t, _ = train_standard(
            att_net, X_tr_n, Y_tr[:, 1], X_val_n, Y_val[:, 1],
            loss_fn=loss_fn, y_min=ATT_MIN, y_max=ATT_MAX,
            batch_size=BATCH_SIZE, max_epochs=MAX_EPOCHS, patience=PATIENCE,
            lr=LR, grad_clip=GRAD_CLIP, log_prefix=f"  [B0-ATT s{seed}] ")
        torch.save(att_net.state_dict(), os.path.join(CKPT_DIR, f"B0_seed{seed}_att.pth"))

        # Save normalization stats for seed 42 (reference)
        if seed == 42:
            np.savez_compressed(os.path.join(DATA_DIR, f"norm_stats_seed{seed}.npz"),
                                 X_mean=X_mean, X_std=X_std)

        att_pred = att_net.predict_physical(X_test_n)
        cbf_pred = cbf_net.predict_physical(X_test_n)
        att_m  = compute_metrics(Y_test[:, 1], att_pred)
        cbf_m  = compute_metrics(Y_test[:, 0], cbf_pred)
        att_iv = compute_interval_metrics(Y_test[:, 1], att_pred, ATT_INTERVALS)
        att_snr = compute_snr_metrics(Y_test[:, 1], att_pred, snr_test, EVAL_SNRS)
        cbf_snr = compute_snr_metrics(Y_test[:, 0], cbf_pred, snr_test, EVAL_SNRS)

        r = {"exp": "B0", "seed": seed, "ATT": att_m, "CBF": cbf_m,
              "ATT_intervals": att_iv, "ATT_SNR": att_snr, "CBF_SNR": cbf_snr,
              "cbf_hist": cbf_hist, "att_hist": att_hist,
              "att_pred": att_pred, "cbf_pred": cbf_pred,
              "X_test_n": X_test_n, "Y_test": Y_test, "snr_test": snr_test,
              "X_mean": X_mean, "X_std": X_std}
        results.append(r)
        log(f"  B0 s{seed}: ATT RMSE={att_m['RMSE']:.4f}s  CBF RMSE={cbf_m['RMSE']:.4f}")

    return results


def run_A1(seeds, b0_results):
    """A1: ATT-stratified training data."""
    log("\n" + "="*70)
    log("EXPERIMENT A1 ? ATT-Stratified Training Data")
    log("="*70)
    results = []
    for seed in seeds:
        log(f"\n  [A1] Seed {seed}")
        (X_tr, Y_tr, snr_tr, X_val, Y_val, snr_val,
         X_test, Y_test, snr_test, X_mean, X_std) = get_datasets(
             seed=seed, att_stratified=True, cache_key=f"strat_{seed}")
        X_tr_n, X_val_n, X_test_n = normalize_split(X_tr, X_val, X_test, X_mean, X_std)

        loss_fn = NormalizedMSE()
        att_net = DNN_G(input_dim=4, y_min=ATT_MIN, y_max=ATT_MAX).to(device)
        att_net, hist, t, _ = train_standard(
            att_net, X_tr_n, Y_tr[:, 1], X_val_n, Y_val[:, 1],
            loss_fn=loss_fn, y_min=ATT_MIN, y_max=ATT_MAX,
            batch_size=BATCH_SIZE, max_epochs=MAX_EPOCHS, patience=PATIENCE,
            lr=LR, grad_clip=GRAD_CLIP, log_prefix=f"  [A1-ATT s{seed}] ")
        torch.save(att_net.state_dict(), os.path.join(CKPT_DIR, f"A1_seed{seed}_att.pth"))

        # Get corresponding B0 CBF model for CBF reporting
        b0r = next((r for r in b0_results if r["seed"] == seed), None)
        cbf_pred = b0r["cbf_pred"] if b0r else None

        att_pred = att_net.predict_physical(X_test_n)
        att_m  = compute_metrics(Y_test[:, 1], att_pred)
        att_iv = compute_interval_metrics(Y_test[:, 1], att_pred, ATT_INTERVALS)
        att_snr = compute_snr_metrics(Y_test[:, 1], att_pred, snr_test, EVAL_SNRS)

        r = {"exp": "A1", "seed": seed, "ATT": att_m,
              "ATT_intervals": att_iv, "ATT_SNR": att_snr,
              "att_pred": att_pred, "cbf_pred": cbf_pred}
        results.append(r)
        log(f"  A1 s{seed}: ATT RMSE={att_m['RMSE']:.4f}s")
    return results


def run_A2(seeds, b0_results, uniform_cache_key="uniform"):
    """A2: ATT-weighted MSE (uniform training data)."""
    log("\n" + "="*70)
    log("EXPERIMENT A2 ? ATT-Weighted MSE")
    log("="*70)
    results = []
    for seed in seeds:
        log(f"\n  [A2] Seed {seed}")
        (X_tr, Y_tr, snr_tr, X_val, Y_val, snr_val,
         X_test, Y_test, snr_test, X_mean, X_std) = get_datasets(seed=seed, cache_key=uniform_cache_key)
        X_tr_n, X_val_n, X_test_n = normalize_split(X_tr, X_val, X_test, X_mean, X_std)

        loss_fn = WeightedNormMSE()
        att_net = DNN_G(input_dim=4, y_min=ATT_MIN, y_max=ATT_MAX).to(device)
        att_net, hist, t, _ = train_standard(
            att_net, X_tr_n, Y_tr[:, 1], X_val_n, Y_val[:, 1],
            loss_fn=loss_fn, y_min=ATT_MIN, y_max=ATT_MAX,
            batch_size=BATCH_SIZE, max_epochs=MAX_EPOCHS, patience=PATIENCE,
            lr=LR, grad_clip=GRAD_CLIP, log_prefix=f"  [A2 s{seed}] ",
            att_tr_phys=Y_tr[:, 1], att_val_phys=Y_val[:, 1])
        torch.save(att_net.state_dict(), os.path.join(CKPT_DIR, f"A2_seed{seed}_att.pth"))

        b0r = next((r for r in b0_results if r["seed"] == seed), None)
        att_pred = att_net.predict_physical(X_test_n)
        att_m  = compute_metrics(Y_test[:, 1], att_pred)
        att_iv = compute_interval_metrics(Y_test[:, 1], att_pred, ATT_INTERVALS)
        att_snr = compute_snr_metrics(Y_test[:, 1], att_pred, snr_test, EVAL_SNRS)

        r = {"exp": "A2", "seed": seed, "ATT": att_m, "ATT_intervals": att_iv,
              "ATT_SNR": att_snr, "att_pred": att_pred,
              "cbf_pred": b0r["cbf_pred"] if b0r else None}
        results.append(r)
        log(f"  A2 s{seed}: ATT RMSE={att_m['RMSE']:.4f}s")
    return results


def run_B1(seeds, b0_results, uniform_cache_key="uniform"):
    """B1: Huber loss."""
    log("\n" + "="*70)
    log("EXPERIMENT B1 ? Huber Loss (delta=0.04 normalized ? 0.1s physical)")
    log("="*70)
    results = []
    for seed in seeds:
        log(f"\n  [B1] Seed {seed}")
        (X_tr, Y_tr, snr_tr, X_val, Y_val, snr_val,
         X_test, Y_test, snr_test, X_mean, X_std) = get_datasets(seed=seed, cache_key=uniform_cache_key)
        X_tr_n, X_val_n, X_test_n = normalize_split(X_tr, X_val, X_test, X_mean, X_std)

        loss_fn = NormalizedHuber(delta=0.04)
        att_net = DNN_G(input_dim=4, y_min=ATT_MIN, y_max=ATT_MAX).to(device)
        att_net, hist, t, _ = train_standard(
            att_net, X_tr_n, Y_tr[:, 1], X_val_n, Y_val[:, 1],
            loss_fn=loss_fn, y_min=ATT_MIN, y_max=ATT_MAX,
            batch_size=BATCH_SIZE, max_epochs=MAX_EPOCHS, patience=PATIENCE,
            lr=LR, grad_clip=GRAD_CLIP, log_prefix=f"  [B1 s{seed}] ")
        torch.save(att_net.state_dict(), os.path.join(CKPT_DIR, f"B1_seed{seed}_att.pth"))

        b0r = next((r for r in b0_results if r["seed"] == seed), None)
        att_pred = att_net.predict_physical(X_test_n)
        att_m  = compute_metrics(Y_test[:, 1], att_pred)
        att_iv = compute_interval_metrics(Y_test[:, 1], att_pred, ATT_INTERVALS)
        att_snr = compute_snr_metrics(Y_test[:, 1], att_pred, snr_test, EVAL_SNRS)

        r = {"exp": "B1", "seed": seed, "ATT": att_m, "ATT_intervals": att_iv,
              "ATT_SNR": att_snr, "att_pred": att_pred,
              "cbf_pred": b0r["cbf_pred"] if b0r else None}
        results.append(r)
        log(f"  B1 s{seed}: ATT RMSE={att_m['RMSE']:.4f}s")
    return results


def run_B2(seeds, b0_results, uniform_cache_key="uniform"):
    """B2: Combined Weighted MSE + Huber, alpha sweep."""
    log("\n" + "="*70)
    log("EXPERIMENT B2 ? Combined Loss (Weighted MSE + Weighted Huber)")
    log("="*70)
    alphas = [0.5, 0.7, 0.9]
    results = []
    for alpha in alphas:
        for seed in seeds:
            log(f"\n  [B2 alpha={alpha}] Seed {seed}")
            (X_tr, Y_tr, snr_tr, X_val, Y_val, snr_val,
             X_test, Y_test, snr_test, X_mean, X_std) = get_datasets(seed=seed, cache_key=uniform_cache_key)
            X_tr_n, X_val_n, X_test_n = normalize_split(X_tr, X_val, X_test, X_mean, X_std)

            loss_fn = CombinedLoss(alpha=alpha, delta=0.04)
            att_net = DNN_G(input_dim=4, y_min=ATT_MIN, y_max=ATT_MAX).to(device)
            att_net, hist, t, _ = train_standard(
                att_net, X_tr_n, Y_tr[:, 1], X_val_n, Y_val[:, 1],
                loss_fn=loss_fn, y_min=ATT_MIN, y_max=ATT_MAX,
                batch_size=BATCH_SIZE, max_epochs=MAX_EPOCHS, patience=PATIENCE,
                lr=LR, grad_clip=GRAD_CLIP, log_prefix=f"  [B2 a{alpha} s{seed}] ",
                att_tr_phys=Y_tr[:, 1], att_val_phys=Y_val[:, 1])
            torch.save(att_net.state_dict(),
                       os.path.join(CKPT_DIR, f"B2_alpha{alpha}_seed{seed}_att.pth"))

            b0r = next((r for r in b0_results if r["seed"] == seed), None)
            att_pred = att_net.predict_physical(X_test_n)
            att_m  = compute_metrics(Y_test[:, 1], att_pred)
            att_iv = compute_interval_metrics(Y_test[:, 1], att_pred, ATT_INTERVALS)
            att_snr = compute_snr_metrics(Y_test[:, 1], att_pred, snr_test, EVAL_SNRS)

            r = {"exp": f"B2_a{alpha}", "alpha": alpha, "seed": seed,
                  "ATT": att_m, "ATT_intervals": att_iv, "ATT_SNR": att_snr,
                  "att_pred": att_pred, "cbf_pred": b0r["cbf_pred"] if b0r else None}
            results.append(r)
            log(f"  B2 a={alpha} s{seed}: ATT RMSE={att_m['RMSE']:.4f}s")
    return results


def run_C_series(seeds, b0_results, uniform_cache_key="uniform"):
    """C0-C3: Temporal feature engineering for ATT."""
    log("\n" + "="*70)
    log("EXPERIMENTS C0-C3 ? Temporal Feature Engineering")
    log("="*70)
    results = []
    for feat_name, (feat_fn, feat_dim) in FEATURE_SETS.items():
        log(f"\n  Feature set {feat_name} (dim={feat_dim})")
        for seed in seeds:
            log(f"    [C-{feat_name}] Seed {seed}")
            (X_tr, Y_tr, snr_tr, X_val, Y_val, snr_val,
             X_test, Y_test, snr_test, X_mean, X_std) = get_datasets(seed=seed, cache_key=uniform_cache_key)

            # Build features
            X_tr_feat  = feat_fn(X_tr)
            X_val_feat = feat_fn(X_val)
            X_test_feat = feat_fn(X_test)

            # Standardize on training features
            X_tr_feat_n, X_val_feat_n, X_test_feat_n, f_mean, f_std = standardize(
                X_tr_feat, X_val_feat, X_test_feat)

            loss_fn = NormalizedMSE()
            att_net = DNN_Extended(input_dim=feat_dim, y_min=ATT_MIN, y_max=ATT_MAX).to(device)
            att_net, hist, t, _ = train_standard(
                att_net, X_tr_feat_n, Y_tr[:, 1], X_val_feat_n, Y_val[:, 1],
                loss_fn=loss_fn, y_min=ATT_MIN, y_max=ATT_MAX,
                batch_size=BATCH_SIZE, max_epochs=MAX_EPOCHS, patience=PATIENCE,
                lr=LR, grad_clip=GRAD_CLIP, log_prefix=f"    [{feat_name} s{seed}] ")
            torch.save(att_net.state_dict(),
                       os.path.join(CKPT_DIR, f"C_{feat_name}_seed{seed}_att.pth"))
            np.savez_compressed(os.path.join(DATA_DIR, f"C_{feat_name}_seed{seed}_feat_stats.npz"),
                                 f_mean=f_mean, f_std=f_std)

            b0r = next((r for r in b0_results if r["seed"] == seed), None)
            att_pred = att_net.predict_physical(X_test_feat_n)
            att_m  = compute_metrics(Y_test[:, 1], att_pred)
            att_iv = compute_interval_metrics(Y_test[:, 1], att_pred, ATT_INTERVALS)
            att_snr = compute_snr_metrics(Y_test[:, 1], att_pred, snr_test, EVAL_SNRS)

            r = {"exp": f"C_{feat_name}", "feat": feat_name, "seed": seed,
                  "ATT": att_m, "ATT_intervals": att_iv, "ATT_SNR": att_snr,
                  "att_pred": att_pred, "cbf_pred": b0r["cbf_pred"] if b0r else None}
            results.append(r)
            log(f"    C-{feat_name} s{seed}: ATT RMSE={att_m['RMSE']:.4f}s")
    return results


def run_D1(seeds, b0_results, uniform_cache_key="uniform"):
    """D1: Dual-branch ATT network (C1 features for temporal branch)."""
    log("\n" + "="*70)
    log("EXPERIMENT D1 ? Dual-Branch ATT Network")
    log("="*70)
    results = []
    for seed in seeds:
        log(f"\n  [D1] Seed {seed}")
        (X_tr, Y_tr, snr_tr, X_val, Y_val, snr_val,
         X_test, Y_test, snr_test, X_mean, X_std) = get_datasets(seed=seed, cache_key=uniform_cache_key)
        X_tr_n, X_val_n, X_test_n = normalize_split(X_tr, X_val, X_test, X_mean, X_std)

        # Temporal features: C1 (diffs, dim=7)
        X_tr_feat  = make_features_C1(X_tr)
        X_val_feat = make_features_C1(X_val)
        X_test_feat = make_features_C1(X_test)
        X_tr_feat_n, X_val_feat_n, X_test_feat_n, _, _ = standardize(
            X_tr_feat, X_val_feat, X_test_feat)

        att_net = DualBranchATT(raw_dim=4, feat_dim=7,
                                 branch_neurons=64, y_min=ATT_MIN, y_max=ATT_MAX).to(device)
        att_net, hist, t, _ = train_dual_branch(
            att_net,
            X_tr_n,  X_tr_feat_n,  Y_tr[:, 1],
            X_val_n, X_val_feat_n, Y_val[:, 1],
            y_min=ATT_MIN, y_max=ATT_MAX,
            batch_size=BATCH_SIZE, max_epochs=MAX_EPOCHS, patience=PATIENCE,
            lr=LR, grad_clip=GRAD_CLIP, log_prefix=f"  [D1 s{seed}] ")
        torch.save(att_net.state_dict(), os.path.join(CKPT_DIR, f"D1_seed{seed}_att.pth"))

        b0r = next((r for r in b0_results if r["seed"] == seed), None)
        att_pred = att_net.predict_physical(X_test_n, X_test_feat_n)
        att_m  = compute_metrics(Y_test[:, 1], att_pred)
        att_iv = compute_interval_metrics(Y_test[:, 1], att_pred, ATT_INTERVALS)
        att_snr = compute_snr_metrics(Y_test[:, 1], att_pred, snr_test, EVAL_SNRS)

        r = {"exp": "D1", "seed": seed, "ATT": att_m, "ATT_intervals": att_iv,
              "ATT_SNR": att_snr, "att_pred": att_pred,
              "cbf_pred": b0r["cbf_pred"] if b0r else None}
        results.append(r)
        log(f"  D1 s{seed}: ATT RMSE={att_m['RMSE']:.4f}s")
    return results


def run_F1(seeds, b0_results, uniform_cache_key="uniform"):
    """F1: Multi-task learning (shared backbone, alpha sweep)."""
    log("\n" + "="*70)
    log("EXPERIMENT F1 ? Multi-Task Learning (ATT-Prioritized)")
    log("="*70)
    configs = [(1.0, 1.0), (0.5, 1.5), (0.25, 1.75), (0.1, 1.9)]
    results = []
    for alpha, beta in configs:
        for seed in seeds:
            log(f"\n  [F1 alpha={alpha} beta={beta}] Seed {seed}")
            (X_tr, Y_tr, snr_tr, X_val, Y_val, snr_val,
             X_test, Y_test, snr_test, X_mean, X_std) = get_datasets(seed=seed, cache_key=uniform_cache_key)
            X_tr_n, X_val_n, X_test_n = normalize_split(X_tr, X_val, X_test, X_mean, X_std)

            loss_fn = MultiTaskLoss(alpha=alpha, beta=beta)
            net = MultiTaskDNN(input_dim=4, n_shared=3, n_neurons=64).to(device)
            net, hist, t, _ = train_multitask(
                net, X_tr_n, Y_tr, X_val_n, Y_val,
                loss_fn=loss_fn, cbf_min=CBF_MIN, cbf_max=CBF_MAX,
                att_min=ATT_MIN, att_max=ATT_MAX,
                batch_size=BATCH_SIZE, max_epochs=MAX_EPOCHS, patience=PATIENCE,
                lr=LR, grad_clip=GRAD_CLIP,
                log_prefix=f"  [F1 a={alpha} b={beta} s{seed}] ")
            torch.save(net.state_dict(),
                       os.path.join(CKPT_DIR, f"F1_a{alpha}_b{beta}_seed{seed}.pth"))

            cbf_pred, att_pred = net.predict_physical(X_test_n)
            att_m  = compute_metrics(Y_test[:, 1], att_pred)
            cbf_m  = compute_metrics(Y_test[:, 0], cbf_pred)
            att_iv = compute_interval_metrics(Y_test[:, 1], att_pred, ATT_INTERVALS)
            att_snr = compute_snr_metrics(Y_test[:, 1], att_pred, snr_test, EVAL_SNRS)

            r = {"exp": f"F1_a{alpha}_b{beta}", "alpha": alpha, "beta": beta,
                  "seed": seed, "ATT": att_m, "CBF": cbf_m,
                  "ATT_intervals": att_iv, "ATT_SNR": att_snr,
                  "att_pred": att_pred, "cbf_pred": cbf_pred}
            results.append(r)
            log(f"  F1 a={alpha} b={beta} s{seed}: ATT RMSE={att_m['RMSE']:.4f}s  CBF RMSE={cbf_m['RMSE']:.4f}")
    return results


def run_identifiability():
    """E1/Identifiability analysis ? Jacobian and condition number."""
    log("\n" + "="*70)
    log("IDENTIFIABILITY ANALYSIS ? Jacobian and Condition Numbers")
    log("="*70)
    from models.physics_local import jacobian_numerical, PLDS, TAU

    rng = np.random.default_rng(42)
    n = 5000
    cbf = rng.uniform(0.0, 100.0, n)
    att = rng.uniform(0.5, 3.0,   n)

    log("  Computing numerical Jacobians over 5000 parameter pairs...")
    J, cond, svals = jacobian_numerical(cbf, att, PLDS, TAU)

    out = {
        "cbf": cbf, "att": att,
        "cond": cond, "svals": svals,
        "J": J
    }
    np.savez_compressed(os.path.join(RESULTS_DIR, "identifiability.npz"), **out)

    # Summary
    att_bins = [(0.5, 1.0), (1.0, 1.5), (1.5, 2.0), (2.0, 2.5), (2.5, 3.0)]
    rows = []
    for lo, hi in att_bins:
        mask = (att >= lo) & (att < hi)
        if mask.sum() == 0: continue
        c_m = cond[mask]
        rows.append({
            "ATT_lo": lo, "ATT_hi": hi, "N": int(mask.sum()),
            "cond_mean": float(c_m.mean()), "cond_median": float(np.median(c_m)),
            "cond_p95": float(np.percentile(c_m, 95)),
            "sv_small_mean": float(svals[mask, 1].mean()),
            "sv_large_mean": float(svals[mask, 0].mean()),
        })
        log(f"  ATT [{lo},{hi}): cond_mean={c_m.mean():.1f}  sv_small={svals[mask,1].mean():.4f}")

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RESULTS_DIR, "identifiability_summary.csv"), index=False)
    log(f"  Saved identifiability analysis to {RESULTS_DIR}/identifiability.npz and .csv")
    return rows


# ???????????????????????????????????????????????????????????????
#  RESULTS AGGREGATION
# ???????????????????????????????????????????????????????????????

def aggregate_results(all_results, b0_results):
    """Build consolidated CSV from all experiment results."""
    # Load existing results to merge
    existing_df = None
    existing_path = os.path.join(RESULTS_DIR, "consolidated_metrics.csv")
    if os.path.exists(existing_path):
        existing_df = pd.read_csv(existing_path)

    # Build B0 lookup from in-memory or disk
    b0_att_rmse = {r["seed"]: r["ATT"]["RMSE"] for r in b0_results}
    if not b0_att_rmse and existing_df is not None:
        b0_rows = existing_df[existing_df["Experiment"] == "B0"]
        b0_att_rmse = dict(zip(b0_rows["Seed"].astype(int), b0_rows["ATT_RMSE"]))

    rows = []

    for r in all_results:
        seed = r.get("seed", -1)
        att_m = r.get("ATT", {})
        cbf_m = r.get("CBF", {})
        row = {
            "Experiment": r.get("exp", "?"),
            "Seed":       seed,
            "ATT_RMSE":   att_m.get("RMSE", np.nan),
            "ATT_MAE":    att_m.get("MAE",  np.nan),
            "ATT_Bias":   att_m.get("Bias", np.nan),
            "ATT_CCC":    att_m.get("Lin_CCC", np.nan),
            "CBF_RMSE":   cbf_m.get("RMSE", np.nan),
            "CBF_MAE":    cbf_m.get("MAE",  np.nan),
            "CBF_Bias":   cbf_m.get("Bias", np.nan),
            "CBF_CCC":    cbf_m.get("Lin_CCC", np.nan),
        }
        b0 = b0_att_rmse.get(seed)
        row["ATT_Improvement_pct"] = att_improvement_pct(b0, att_m.get("RMSE", b0)) if b0 else np.nan
        rows.append(row)

    df = pd.DataFrame(rows)
    if existing_df is not None and not df.empty:
        exp_ids = df["Experiment"].unique().tolist()
        keep = existing_df[~existing_df["Experiment"].isin(exp_ids)]
        df = pd.concat([keep, df], ignore_index=True)
    df.to_csv(os.path.join(RESULTS_DIR, "consolidated_metrics.csv"), index=False)
    log(f"\nSaved consolidated_metrics.csv ({len(df)} rows)")
    return df


def save_interval_csv(all_results, b0_results):
    """Save ATT interval-wise metrics."""
    rows = []
    for r in all_results:
        for iv in r.get("ATT_intervals", []):
            row = {"Experiment": r.get("exp"), "Seed": r.get("seed"),
                   **iv}
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RESULTS_DIR, "att_interval_metrics.csv"), index=False)
    log(f"Saved att_interval_metrics.csv")
    return df


def save_snr_csv(all_results):
    rows = []
    for r in all_results:
        for s in r.get("ATT_SNR", []):
            row = {"Experiment": r.get("exp"), "Seed": r.get("seed"),
                   "Parameter": "ATT", **s}
            rows.append(row)
        for s in r.get("CBF_SNR", []):
            row = {"Experiment": r.get("exp"), "Seed": r.get("seed"),
                   "Parameter": "CBF", **s}
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RESULTS_DIR, "snr_metrics.csv"), index=False)
    log("Saved snr_metrics.csv")
    return df


def verify_submitted_manifest():
    """Verify submitted h-delm folder unchanged."""
    import hashlib
    manifest_path = os.path.join(REPO_DIR, "submited_hdelm_sha256_manifest.json")
    if not os.path.exists(manifest_path):
        log("WARNING: Manifest file not found ? cannot verify submitted folder.")
        return False
    with open(manifest_path) as f:
        original = json.load(f)

    submitted_root = os.path.join(REPO_DIR, "submited h-delm")
    changed = []
    for rel, orig_hash in original.items():
        fpath = os.path.join(submitted_root, rel)
        if not os.path.exists(fpath):
            changed.append(f"MISSING: {rel}")
            continue
        h = hashlib.sha256()
        with open(fpath, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
        if h.hexdigest() != orig_hash:
            changed.append(f"MODIFIED: {rel}")

    if changed:
        log("[WARN] SUBMITTED H-DELM INTEGRITY VIOLATION:")
        for c in changed:
            log(f"    {c}")
        return False
    else:
        log("[OK] Submitted H-DELM folder verified unchanged.")
        return True


# ???????????????????????????????????????????????????????????????
#  MAIN
# ???????????????????????????????????????????????????????????????

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp", default="all",
                        help="Which experiment(s) to run: all, B0, A1, A2, B1, B2, C, D1, F1, ident, pilot")
    parser.add_argument("--seeds", default="pilot",
                        help="pilot (3 seeds) or full (5 seeds)")
    args = parser.parse_args()

    with open(LOG_FILE, "w", encoding="utf-8") as f:
        f.write(f"ATT OPTIMIZATION 4-PLD EXPERIMENTS\nStarted: {time.ctime()}\n\n")

    log(f"Device: {device}")
    log(f"Torch: {torch.__version__}")
    log(f"Seeds mode: {args.seeds}")
    log(f"Experiment(s): {args.exp}")

    seeds = PILOT_SEEDS if args.seeds == "pilot" else FULL_SEEDS
    run_all = args.exp in ("all", "pilot")

    # Verify submitted folder
    verify_submitted_manifest()

    # ?? Always run B0 first ??????????????????????????????????
    all_results = []
    b0_results  = []

    if run_all or args.exp == "B0":
        b0_results = run_B0(seeds, data_cache_key=f"uniform_{seeds[0]}")
        all_results.extend(b0_results)

    if not b0_results:
        log("WARNING: B0 not run ? interval improvement% will not be computed for non-B0 experiments.")

    # ?? Remaining experiments ????????????????????????????????
    if run_all or args.exp == "A1":
        res = run_A1(seeds, b0_results)
        all_results.extend(res)

    if run_all or args.exp == "A2":
        res = run_A2(seeds, b0_results, uniform_cache_key=f"uniform_{seeds[0]}")
        all_results.extend(res)

    if run_all or args.exp == "B1":
        res = run_B1(seeds, b0_results, uniform_cache_key=f"uniform_{seeds[0]}")
        all_results.extend(res)

    if run_all or args.exp == "B2":
        res = run_B2(seeds, b0_results, uniform_cache_key=f"uniform_{seeds[0]}")
        all_results.extend(res)

    if run_all or args.exp == "C":
        res = run_C_series(seeds, b0_results, uniform_cache_key=f"uniform_{seeds[0]}")
        all_results.extend(res)

    if run_all or args.exp == "D1":
        res = run_D1(seeds, b0_results, uniform_cache_key=f"uniform_{seeds[0]}")
        all_results.extend(res)

    if run_all or args.exp == "F1":
        res = run_F1(seeds, b0_results, uniform_cache_key=f"uniform_{seeds[0]}")
        all_results.extend(res)

    if run_all or args.exp == "ident":
        run_identifiability()

    # ?? Save CSVs ????????????????????????????????????????????
    if all_results:
        aggregate_results(all_results, b0_results if b0_results else [])
        save_interval_csv(all_results, b0_results if b0_results else [])
        save_snr_csv(all_results)

    # Final integrity check
    log("\n-- Final Integrity Verification --")
    verify_submitted_manifest()

    log(f"\nAll experiments complete. Results in: {RESULTS_DIR}")
    log(f"Log: {LOG_FILE}")


if __name__ == "__main__":
    main()
