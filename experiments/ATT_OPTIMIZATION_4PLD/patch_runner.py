content = open('d:/dnn vs dnn elm/experiments/ATT_OPTIMIZATION_4PLD/run_experiments.py', encoding='utf-8').read()

# Patch aggregate_results to load B0 from disk if not in session
old_sig = 'def aggregate_results(all_results, b0_results):\n    """Build consolidated CSV from all experiment results."""\n    rows = []\n    b0_att_rmse = {r["seed"]: r["ATT"]["RMSE"] for r in b0_results}'

new_sig = '''def aggregate_results(all_results, b0_results):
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

    rows = []'''

content = content.replace(old_sig, new_sig)

# Patch save to merge
old_save = '''    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RESULTS_DIR, "consolidated_metrics.csv"), index=False)'''

new_save = '''    df = pd.DataFrame(rows)
    if existing_df is not None and not df.empty:
        exp_ids = df["Experiment"].unique().tolist()
        keep = existing_df[~existing_df["Experiment"].isin(exp_ids)]
        df = pd.concat([keep, df], ignore_index=True)
    df.to_csv(os.path.join(RESULTS_DIR, "consolidated_metrics.csv"), index=False)'''

content = content.replace(old_save, new_save)

open('d:/dnn vs dnn elm/experiments/ATT_OPTIMIZATION_4PLD/run_experiments.py', 'w', encoding='utf-8').write(content)
print('Patched successfully')

