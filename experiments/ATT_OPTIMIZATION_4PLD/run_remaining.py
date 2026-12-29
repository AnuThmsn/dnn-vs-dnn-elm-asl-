"""
run_remaining.py — Sequential runner for A1 through F1 after B0 is complete.
Loads B0 baseline from disk to compute improvement percentages.
"""

import os, sys, subprocess, time

EXP_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.dirname(os.path.dirname(EXP_DIR))
LOG_DIR = os.path.join(EXP_DIR, "logs")
os.makedirs(LOG_DIR, exist_ok=True)

EXPS = ["A2", "B1", "B2", "C", "D1", "F1"]

def run_exp(exp_id, seeds="pilot"):
    log_file = os.path.join(LOG_DIR, f"{exp_id}_pilot.log")
    print(f"\n{'='*60}", flush=True)
    print(f"Starting experiment: {exp_id}", flush=True)
    print(f"Log: {log_file}", flush=True)
    print(f"{'='*60}", flush=True)

    cmd = [
        sys.executable,
        os.path.join(EXP_DIR, "run_experiments.py"),
        "--exp", exp_id,
        "--seeds", seeds
    ]
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"

    with open(log_file, "w", encoding="utf-8") as f:
        proc = subprocess.run(cmd, cwd=REPO_DIR, env=env,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, encoding="utf-8", errors="replace")
        f.write(proc.stdout)
    
    print(proc.stdout[-3000:], flush=True)  # print tail
    if proc.returncode != 0:
        print(f"[ERROR] {exp_id} exited with code {proc.returncode}", flush=True)
    else:
        print(f"[DONE] {exp_id} completed successfully.", flush=True)
    return proc.returncode


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--exps", nargs="+", default=EXPS)
    parser.add_argument("--seeds", default="pilot")
    args = parser.parse_args()

    t0 = time.time()
    for exp_id in args.exps:
        rc = run_exp(exp_id, seeds=args.seeds)
        if rc != 0:
            print(f"[WARN] {exp_id} failed, continuing to next...", flush=True)

    elapsed = time.time() - t0
    print(f"\nAll experiments finished in {elapsed/60:.1f} min.", flush=True)

