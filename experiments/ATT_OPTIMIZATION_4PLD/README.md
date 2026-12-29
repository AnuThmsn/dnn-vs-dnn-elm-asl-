# ATT Optimization 4-PLD Experiments

## Overview
Independent experimental study to investigate and improve ATT estimation using the existing four PLDs:
```
PLDS = [1.525, 2.025, 2.525, 3.025] seconds
```

**Critical constraint:** The `submited h-delm/` directory and all its contents are preserved unchanged throughout these experiments.

## Experiment Structure
```
ATT_OPTIMIZATION_4PLD/
├── configs/base_config.py          # Frozen physics + training constants
├── models/
│   ├── physics_local.py            # Self-contained Buxton GKM copy
│   ├── dnn_models.py               # All DNN architectures
│   └── features.py                 # C0-C3 temporal feature engineering
├── losses/losses.py                # All loss functions (MSE, Huber, combined, multi-task)
├── training/
│   ├── data_generator.py           # Dataset generation (uniform + stratified)
│   └── trainer.py                  # Unified training loop (sample-weighted metrics)
├── evaluation/
│   ├── metrics.py                  # RMSE, MAE, CCC, interval-wise, SNR-wise
│   └── generate_figures.py         # Publication figures
├── run_experiments.py              # Master execution driver
├── data/                           # Generated datasets (cached)
├── checkpoints/                    # Saved best model checkpoints
├── results/                        # CSV outputs
├── figures/                        # PNG + PDF figures
└── logs/                           # Execution logs
```

## Experiments
| ID | Description | ATT Loss | Training Data |
|---|---|---|---|
| B0 | Reproduced DNN-G baseline | Normalized MSE | Uniform |
| A1 | ATT-stratified data | Normalized MSE | Stratified |
| A2 | ATT-weighted MSE | Weighted MSE | Uniform |
| B1 | Huber loss | Huber (δ=0.04) | Uniform |
| B2 | Combined loss | α·WMSE + (1-α)·WHuber | Uniform |
| C0-C3 | Temporal features | Normalized MSE | Uniform |
| D1 | Dual-branch ATT | Normalized MSE | Uniform |
| E1 | Physics-informed (identifiability) | — | — |
| F1 | Multi-task learning | α·CBF + β·ATT MSE | Uniform |

## Execution

### Pilot run (3 seeds, all experiments):
```
cd "d:\dnn vs dnn elm"
python experiments/ATT_OPTIMIZATION_4PLD/run_experiments.py --exp all --seeds pilot
```

### Full run (5 seeds), single experiment:
```
python experiments/ATT_OPTIMIZATION_4PLD/run_experiments.py --exp B0 --seeds full
python experiments/ATT_OPTIMIZATION_4PLD/run_experiments.py --exp A1 --seeds full
python experiments/ATT_OPTIMIZATION_4PLD/run_experiments.py --exp A2 --seeds full
python experiments/ATT_OPTIMIZATION_4PLD/run_experiments.py --exp B1 --seeds full
python experiments/ATT_OPTIMIZATION_4PLD/run_experiments.py --exp B2 --seeds full
python experiments/ATT_OPTIMIZATION_4PLD/run_experiments.py --exp C --seeds full
python experiments/ATT_OPTIMIZATION_4PLD/run_experiments.py --exp D1 --seeds full
python experiments/ATT_OPTIMIZATION_4PLD/run_experiments.py --exp F1 --seeds full
python experiments/ATT_OPTIMIZATION_4PLD/run_experiments.py --exp ident --seeds pilot
```

### Generate figures:
```
python experiments/ATT_OPTIMIZATION_4PLD/evaluation/generate_figures.py
```

## Physics Constants (frozen)
| Constant | Value | Source |
|---|---|---|
| PLDs | [1.525, 2.025, 2.525, 3.025] s | experiments/physics.py |
| τ (label duration) | 1.8 s | experiments/physics.py |
| T1t (tissue T1) | 1.2 s | experiments/physics.py |
| T1a (blood T1) | 1.66 s | experiments/physics.py |
| α (inversion eff.) | 0.85 | experiments/physics.py |
| β (transit atten.) | 0.75 | experiments/physics.py |
| λ (partition coeff.) | 0.9 mL/g | experiments/physics.py |
| CBF range | [0, 100] mL/100g/min | experiments/physics.py |
| ATT range | [0.5, 3.0] s | experiments/physics.py |

## Submitted H-DELM Baseline Results (reference)
From `submited h-delm/results/final_metrics.csv`:
| SNR | Model | ATT RMSE (s) | CBF RMSE |
|---|---|---|---|
| 10 | DNN-G | 0.3579 | 4.109 |
| 10 | H-DELM V2 | 0.3583 | 4.036 |
| 15 | DNN-G | 0.3087 | 3.282 |
| 20 | DNN-G | 0.2958 | 2.975 |

**Selection threshold:** ≥15% ATT RMSE reduction relative to B0.

