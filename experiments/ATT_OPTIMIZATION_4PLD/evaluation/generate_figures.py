"""
generate_figures.py — Produce all required figures for ATT optimization report.
Run after run_experiments.py has completed.
"""

import os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

EXP_DIR  = os.path.dirname(os.path.abspath(__file__))
FIG_DIR  = os.path.join(EXP_DIR, "figures")
RES_DIR  = os.path.join(EXP_DIR, "results")
os.makedirs(FIG_DIR, exist_ok=True)

ATT_INTERVALS = [(0.5, 1.0), (1.0, 1.5), (1.5, 2.0), (2.0, 2.5), (2.5, 3.0)]
EVAL_SNRS     = [10, 15, 20]


def load_csv(name):
    p = os.path.join(RES_DIR, name)
    if os.path.exists(p):
        return pd.read_csv(p)
    print(f"[generate_figures] Missing: {p}")
    return None


def save_fig(fig, name, dpi=200):
    fig.savefig(os.path.join(FIG_DIR, name + ".png"), dpi=dpi, bbox_inches="tight")
    fig.savefig(os.path.join(FIG_DIR, name + ".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {name}")


# ─────────────────────────────────────────────────────────────
# 1. Overall ATT RMSE comparison across experiments
# ─────────────────────────────────────────────────────────────
def fig_overall_att_rmse():
    df = load_csv("consolidated_metrics.csv")
    if df is None: return
    # Aggregate mean ± std over seeds per experiment
    grp = df.groupby("Experiment")["ATT_RMSE"].agg(["mean", "std"]).reset_index()
    grp = grp.sort_values("mean")

    fig, ax = plt.subplots(figsize=(12, 5))
    colors = ["#276FBF" if "B0" in r else "#D1495B" for r in grp["Experiment"]]
    ax.bar(range(len(grp)), grp["mean"], yerr=grp["std"].fillna(0),
            capsize=4, color=colors, alpha=0.85)
    ax.set_xticks(range(len(grp)))
    ax.set_xticklabels(grp["Experiment"], rotation=40, ha="right", fontsize=8)
    ax.set_ylabel("ATT RMSE (s)")
    ax.set_title("ATT RMSE — All Experiments (mean ± std over seeds)\nBlue = baseline B0")
    ax.axhline(grp.loc[grp["Experiment"] == "B0", "mean"].values[0]
               if "B0" in grp["Experiment"].values else 0,
               color="navy", linestyle="--", lw=1.2, label="B0 Baseline")
    ax.legend(); ax.grid(axis="y", alpha=0.3)
    save_fig(fig, "fig01_att_rmse_comparison")


# ─────────────────────────────────────────────────────────────
# 2. ATT interval-wise RMSE comparison
# ─────────────────────────────────────────────────────────────
def fig_interval_rmse():
    df = load_csv("att_interval_metrics.csv")
    if df is None: return

    exps = df["Experiment"].unique()
    n_intervals = 5
    iv_labels = ["0.5-1.0", "1.0-1.5", "1.5-2.0", "2.0-2.5", "2.5-3.0"]

    fig, ax = plt.subplots(figsize=(12, 5))
    width = 0.8 / max(len(exps), 1)
    for i, exp in enumerate(exps):
        sub = df[df["Experiment"] == exp].groupby("ATT_lo")["RMSE"].mean()
        vals = [sub.get(lo, np.nan) for lo, _ in ATT_INTERVALS]
        x = np.arange(n_intervals) + i * width
        ax.bar(x, vals, width=width * 0.9, label=exp, alpha=0.8)

    ax.set_xticks(np.arange(n_intervals) + 0.4)
    ax.set_xticklabels(iv_labels)
    ax.set_ylabel("ATT RMSE (s)")
    ax.set_title("ATT Interval-wise RMSE by Experiment")
    ax.legend(fontsize=7, ncol=3); ax.grid(axis="y", alpha=0.3)
    save_fig(fig, "fig02_att_interval_rmse")


# ─────────────────────────────────────────────────────────────
# 3. SNR-wise ATT RMSE
# ─────────────────────────────────────────────────────────────
def fig_snr_att_rmse():
    df = load_csv("snr_metrics.csv")
    if df is None: return
    att_df = df[df["Parameter"] == "ATT"]
    exps   = att_df["Experiment"].unique()

    fig, ax = plt.subplots(figsize=(8, 5))
    for exp in exps:
        sub = att_df[att_df["Experiment"] == exp].groupby("SNR")["RMSE"].mean()
        ax.plot(sub.index, sub.values, marker="o", label=exp, lw=1.5)
    ax.set_xlabel("SNR (dB)"); ax.set_ylabel("ATT RMSE (s)")
    ax.set_title("SNR-wise ATT RMSE by Experiment")
    ax.legend(fontsize=7, ncol=2); ax.grid(alpha=0.3)
    save_fig(fig, "fig03_snr_att_rmse")


# ─────────────────────────────────────────────────────────────
# 4. Identifiability — condition number vs ATT
# ─────────────────────────────────────────────────────────────
def fig_identifiability():
    path = os.path.join(RES_DIR, "identifiability.npz")
    if not os.path.exists(path):
        print("Identifiability results not found."); return
    data = np.load(path)
    att, cond = data["att"], data["cond"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Condition number vs ATT
    axes[0].scatter(att, cond, s=2, alpha=0.15, color="#276FBF")
    axes[0].set_xlabel("ATT (s)"); axes[0].set_ylabel("Condition number")
    axes[0].set_yscale("log")
    axes[0].set_title("Jacobian condition number vs ATT\n(log scale)")

    # Singular values
    svals = data["svals"]
    axes[1].scatter(att, svals[:, 1], s=2, alpha=0.15, label="Smaller SV", color="#D1495B")
    axes[1].scatter(att, svals[:, 0], s=2, alpha=0.10, label="Larger SV", color="#276FBF")
    axes[1].set_xlabel("ATT (s)"); axes[1].set_ylabel("Singular value")
    axes[1].set_title("Jacobian singular values vs ATT")
    axes[1].legend()

    fig.suptitle("4-PLD ASL Signal Identifiability Analysis\nPLDs=[1.525, 2.025, 2.525, 3.025] s")
    save_fig(fig, "fig04_identifiability")


# ─────────────────────────────────────────────────────────────
# 5. ATT improvement % bar chart
# ─────────────────────────────────────────────────────────────
def fig_improvement_pct():
    df = load_csv("consolidated_metrics.csv")
    if df is None: return
    grp = df.groupby("Experiment")["ATT_Improvement_pct"].agg(["mean", "std"]).reset_index()
    grp = grp[grp["Experiment"] != "B0"].sort_values("mean", ascending=False)
    if grp.empty: return

    fig, ax = plt.subplots(figsize=(10, 4))
    colors = ["#2a9d8f" if v >= 0 else "#e76f51" for v in grp["mean"]]
    ax.bar(range(len(grp)), grp["mean"], yerr=grp["std"].fillna(0),
            capsize=4, color=colors, alpha=0.85)
    ax.axhline(0, color="black", lw=0.8, linestyle="--")
    ax.axhline(15, color="green", lw=1.0, linestyle=":", label="15% target")
    ax.set_xticks(range(len(grp)))
    ax.set_xticklabels(grp["Experiment"], rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("ATT RMSE improvement vs B0 (%)")
    ax.set_title("Relative ATT RMSE Improvement over B0 Baseline (positive = better)")
    ax.legend(); ax.grid(axis="y", alpha=0.3)
    save_fig(fig, "fig05_att_improvement_pct")


def main():
    print("Generating figures...")
    fig_overall_att_rmse()
    fig_interval_rmse()
    fig_snr_att_rmse()
    fig_identifiability()
    fig_improvement_pct()
    print(f"\nAll figures saved in: {FIG_DIR}")


if __name__ == "__main__":
    main()

