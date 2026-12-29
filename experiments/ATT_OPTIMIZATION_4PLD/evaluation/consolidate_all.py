"""
consolidate_all.py — Merge all per-experiment CSV results into master tables.
Run after all experiments complete.
"""

import os, sys, json
import numpy as np
import pandas as pd

EXP_DIR  = os.path.dirname(os.path.abspath(__file__))
RES_DIR  = os.path.join(EXP_DIR, "results")
LOGS_DIR = os.path.join(EXP_DIR, "logs")

SUBMITTED_REF = {  # from submited h-delm/results/final_metrics.csv
    "DNN-G_SNR10_ATT_RMSE": 0.3579,
    "DNN-G_SNR15_ATT_RMSE": 0.3087,
    "DNN-G_SNR20_ATT_RMSE": 0.2958,
    "DNN-G_all_ATT_RMSE":   0.3219,
}

def att_improvement(baseline_rmse, new_rmse):
    return 100.0 * (baseline_rmse - new_rmse) / (baseline_rmse + 1e-30)


def main():
    # Load consolidated per-experiment metrics
    df = pd.read_csv(os.path.join(RES_DIR, "consolidated_metrics.csv"))

    # Extract B0 baseline (mean across seeds)
    b0 = df[df["Experiment"] == "B0"]
    if b0.empty:
        print("ERROR: B0 results not found!")
        return
    b0_att_mean = b0["ATT_RMSE"].mean()
    b0_cbf_mean = b0["CBF_RMSE"].mean()
    print(f"B0 Baseline: ATT RMSE = {b0_att_mean:.4f}s  CBF RMSE = {b0_cbf_mean:.4f}")
    print(f"Submitted DNN-G (reference): ATT RMSE = {SUBMITTED_REF['DNN-G_all_ATT_RMSE']:.4f}s")

    # Per-experiment summary
    summary = []
    for exp_id, grp in df.groupby("Experiment"):
        att_mean = grp["ATT_RMSE"].mean()
        att_std  = grp["ATT_RMSE"].std()
        cbf_mean = grp["CBF_RMSE"].mean()
        cbf_std  = grp["CBF_RMSE"].std()
        att_mae  = grp["ATT_MAE"].mean()
        att_bias = grp["ATT_Bias"].mean()
        att_ccc  = grp["ATT_CCC"].mean()
        cbf_mae  = grp["CBF_MAE"].mean() if "CBF_MAE" in grp.columns else np.nan

        pct_imp  = att_improvement(b0_att_mean, att_mean)
        meets_threshold = pct_imp >= 15.0 and att_mean < b0_att_mean

        summary.append({
            "Experiment":         exp_id,
            "N_seeds":            len(grp),
            "ATT_RMSE_mean":      round(att_mean, 5),
            "ATT_RMSE_std":       round(att_std, 5) if not np.isnan(att_std) else 0.0,
            "ATT_MAE_mean":       round(att_mae, 5),
            "ATT_Bias_mean":      round(att_bias, 5),
            "ATT_CCC_mean":       round(att_ccc, 5),
            "CBF_RMSE_mean":      round(cbf_mean, 5) if not np.isnan(cbf_mean) else np.nan,
            "CBF_RMSE_std":       round(cbf_std, 5) if not np.isnan(cbf_std) else np.nan,
            "CBF_MAE_mean":       round(cbf_mae, 5) if not np.isnan(cbf_mae) else np.nan,
            "ATT_Improvement_pct": round(pct_imp, 3),
            "Meets_15pct_threshold": meets_threshold,
        })

    summary_df = pd.DataFrame(summary).sort_values("ATT_RMSE_mean")
    summary_path = os.path.join(RES_DIR, "EXPERIMENT_SUMMARY.csv")
    summary_df.to_csv(summary_path, index=False)
    print(f"\nExperiment summary saved: {summary_path}")
    print(summary_df[["Experiment", "ATT_RMSE_mean", "ATT_RMSE_std",
                        "CBF_RMSE_mean", "ATT_Improvement_pct", "Meets_15pct_threshold"]].to_string(index=False))

    # ATT interval table
    iv_path = os.path.join(RES_DIR, "att_interval_metrics.csv")
    if os.path.exists(iv_path):
        iv_df = pd.read_csv(iv_path)
        iv_pivot = iv_df.groupby(["Experiment", "ATT_lo", "ATT_hi"])["RMSE"].mean().reset_index()
        iv_pivot["interval"] = iv_pivot["ATT_lo"].map(str) + "-" + iv_pivot["ATT_hi"].map(str)
        iv_wide = iv_pivot.pivot(index="Experiment", columns="interval", values="RMSE")
        iv_wide.to_csv(os.path.join(RES_DIR, "att_interval_wide.csv"))
        print(f"\nATT interval pivot:\n{iv_wide.round(4).to_string()}")

    # SNR table
    snr_path = os.path.join(RES_DIR, "snr_metrics.csv")
    if os.path.exists(snr_path):
        snr_df = pd.read_csv(snr_path)
        att_snr = snr_df[snr_df["Parameter"] == "ATT"]
        snr_pivot = att_snr.groupby(["Experiment", "SNR"])["RMSE"].mean().reset_index()
        snr_wide = snr_pivot.pivot(index="Experiment", columns="SNR", values="RMSE")
        snr_wide.columns = [f"ATT_RMSE_SNR{int(c)}" for c in snr_wide.columns]
        snr_wide.to_csv(os.path.join(RES_DIR, "snr_wide_att.csv"))
        print(f"\nATT SNR-wise:\n{snr_wide.round(4).to_string()}")

    # Print final comparison table (Markdown)
    print("\n\n## Final Experiment Comparison Table")
    print("| Model | ATT RMSE | ATT MAE | ATT Bias | ATT CCC | CBF RMSE | Improvement over B0 | Meets 15% target |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for _, row in summary_df.iterrows():
        cbf = f"{row['CBF_RMSE_mean']:.4f}" if not np.isnan(row.get('CBF_RMSE_mean', np.nan)) else "—"
        print(f"| {row['Experiment']} | {row['ATT_RMSE_mean']:.4f} ± {row['ATT_RMSE_std']:.4f} "
              f"| {row['ATT_MAE_mean']:.4f} | {row['ATT_Bias_mean']:.4f} | {row['ATT_CCC_mean']:.4f} "
              f"| {cbf} | {row['ATT_Improvement_pct']:+.2f}% | {'YES' if row['Meets_15pct_threshold'] else 'NO'} |")


if __name__ == "__main__":
    main()

