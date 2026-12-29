"""
run_chain.py — Runs all remaining experiments B1→B2→C→D1→F1 sequentially.
Properly merges results into consolidated CSV using B0 as reference.
"""
import os, sys, subprocess, time, json
import numpy as np
import pandas as pd

EXP_DIR  = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.dirname(os.path.dirname(EXP_DIR))
RES_DIR  = os.path.join(EXP_DIR, "results")
LOGS_DIR = os.path.join(EXP_DIR, "logs")
os.makedirs(LOGS_DIR, exist_ok=True)

PYTHON = sys.executable

# B0 ground truth (from pilot run logs)
B0_SEEDS = {
    42:   {"ATT_RMSE": 0.3252405967423333, "ATT_MAE": 0.21673709278901418,
           "ATT_Bias": -0.007956918140252432, "ATT_CCC": 0.8845073439960311,
           "CBF_RMSE": 3.5602992710268326},
    123:  {"ATT_RMSE": 0.3260775957049334, "ATT_MAE": 0.21745040168762206,
           "ATT_Bias": -0.005907357279459635, "ATT_CCC": 0.8850514424861927,
           "CBF_RMSE": 3.5631599967490133},
    2026: {"ATT_RMSE": 0.3250175339684197, "ATT_MAE": 0.2161838147242864,
           "ATT_Bias":  0.004063227073351542, "ATT_CCC": 0.8844777447159536,
           "CBF_RMSE": 3.5571069258497556},
}
B0_ATT_MEAN = np.mean([v["ATT_RMSE"] for v in B0_SEEDS.values()])


def ensure_b0_in_csv():
    """Ensure B0 rows are in the consolidated CSV."""
    csv_path = os.path.join(RES_DIR, "consolidated_metrics.csv")
    b0_rows = []
    for seed, m in B0_SEEDS.items():
        b0_rows.append({
            "Experiment": "B0", "Seed": seed,
            "ATT_RMSE": m["ATT_RMSE"], "ATT_MAE": m["ATT_MAE"],
            "ATT_Bias": m["ATT_Bias"], "ATT_CCC": m["ATT_CCC"],
            "CBF_RMSE": m["CBF_RMSE"], "CBF_MAE": float("nan"),
            "CBF_Bias": float("nan"), "CBF_CCC": float("nan"),
            "ATT_Improvement_pct": 0.0,
        })
    b0_df = pd.DataFrame(b0_rows)

    if os.path.exists(csv_path):
        existing = pd.read_csv(csv_path)
        if "B0" not in existing["Experiment"].values:
            merged = pd.concat([b0_df, existing], ignore_index=True)
            merged.to_csv(csv_path, index=False)
            print(f"Prepended B0 rows to existing CSV.")
        else:
            print("B0 already present in consolidated CSV.")
    else:
        b0_df.to_csv(csv_path, index=False)
        print("Created consolidated CSV with B0 rows.")


def run_exp(exp_id, seeds="pilot"):
    log_path = os.path.join(LOGS_DIR, f"{exp_id}_pilot.log")
    print(f"\n{'='*60}", flush=True)
    print(f"Running experiment: {exp_id}", flush=True)
    t0 = time.time()

    cmd = [PYTHON,
           os.path.join(EXP_DIR, "run_experiments.py"),
           "--exp", exp_id, "--seeds", seeds]
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"

    result = subprocess.run(cmd, cwd=REPO_DIR, env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, encoding="utf-8", errors="replace")

    with open(log_path, "w", encoding="utf-8") as f:
        f.write(result.stdout)

    # Print last 30 lines
    lines = result.stdout.strip().split("\n")
    print("\n".join(lines[-30:]), flush=True)

    elapsed = time.time() - t0
    print(f"\n[{'OK' if result.returncode == 0 else 'FAIL'}] {exp_id} in {elapsed/60:.1f} min", flush=True)
    return result.returncode


def main():
    ensure_b0_in_csv()
    exps = ["B1", "B2", "C", "D1", "F1"]
    t0 = time.time()
    for exp_id in exps:
        rc = run_exp(exp_id)
        if rc != 0:
            print(f"[WARN] {exp_id} failed (rc={rc}), continuing...", flush=True)
        ensure_b0_in_csv()  # re-ensure after each (in case of overwrite)

    print(f"\nChain complete in {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()

