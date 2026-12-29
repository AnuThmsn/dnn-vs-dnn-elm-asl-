"""
trainer.py — Unified training loop for all experiments.
Supports: standard, weighted, Huber, combined, multi-task losses.
Correctly aggregates metrics sample-weightedly (not by averaging batch means).
"""

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import copy, time

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train_standard(net, X_tr_n, Y_tr_phys, X_val_n, Y_val_phys,
                   loss_fn=None, y_min=0.0, y_max=100.0,
                   batch_size=512, max_epochs=200, patience=10,
                   lr=1e-3, grad_clip=1.0, log_prefix="",
                   att_tr_phys=None, att_val_phys=None):
    """
    Trains any single-output DNN (DNN_G, DNN_Extended).
    loss_fn: callable(pred_norm, y_norm, att_phys=...) → scalar tensor.
    att_tr_phys / att_val_phys: needed for ATT-aware losses.
    """
    if loss_fn is None:
        loss_fn = nn.MSELoss()

    y_range = y_max - y_min
    Y_tr_norm  = ((Y_tr_phys - y_min) / y_range).astype(np.float32)
    Y_val_norm = ((Y_val_phys - y_min) / y_range).astype(np.float32)

    tensors_tr  = [torch.from_numpy(X_tr_n), torch.from_numpy(Y_tr_norm).unsqueeze(1)]
    tensors_val = [torch.from_numpy(X_val_n), torch.from_numpy(Y_val_norm).unsqueeze(1)]

    if att_tr_phys is not None:
        tensors_tr.append(torch.from_numpy(att_tr_phys.astype(np.float32)))
    if att_val_phys is not None:
        tensors_val.append(torch.from_numpy(att_val_phys.astype(np.float32)))

    ds_tr  = TensorDataset(*tensors_tr)
    ds_val = TensorDataset(*tensors_val)
    ld_tr  = DataLoader(ds_tr,  batch_size=batch_size, shuffle=True,  pin_memory=False)
    ld_val = DataLoader(ds_val, batch_size=batch_size, shuffle=False, pin_memory=False)

    net = net.to(device)
    opt = torch.optim.Adam(net.parameters(), lr=lr)

    best_val_loss, best_state, no_imp = float("inf"), copy.deepcopy(net.state_dict()), 0
    history = []
    t0 = time.time()

    for epoch in range(max_epochs):
        net.train()
        tr_loss_sum, tr_n = 0.0, 0
        for batch in ld_tr:
            x_b, y_b = batch[0].to(device), batch[1].to(device)
            att_b = batch[2].to(device) if len(batch) > 2 else None
            opt.zero_grad()
            pred = net.forward_normalized(x_b)
            loss = loss_fn(pred, y_b, att_phys=att_b)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), grad_clip)
            opt.step()
            tr_loss_sum += loss.item() * x_b.shape[0]
            tr_n += x_b.shape[0]
        tr_loss = tr_loss_sum / tr_n

        net.eval()
        val_loss_sum, val_n = 0.0, 0
        with torch.no_grad():
            for batch in ld_val:
                x_b, y_b = batch[0].to(device), batch[1].to(device)
                att_b = batch[2].to(device) if len(batch) > 2 else None
                pred  = net.forward_normalized(x_b)
                # Use plain MSE for validation regardless of train loss (fair comparison)
                val_loss_sum += ((pred - y_b) ** 2).sum().item()
                val_n += x_b.shape[0]
        val_loss = val_loss_sum / val_n
        val_rmse = np.sqrt(val_loss) * y_range

        history.append({
            "epoch": epoch + 1,
            "train_loss": tr_loss,
            "val_loss": val_loss,
            "val_rmse_physical": val_rmse,
        })

        if epoch % 10 == 0 or epoch == max_epochs - 1:
            print(f"{log_prefix}Ep {epoch+1:3d}: tr={tr_loss:.6f} | val_mse={val_loss:.6f} "
                  f"val_RMSE={val_rmse:.4f}", flush=True)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state    = copy.deepcopy(net.state_dict())
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= patience:
                print(f"{log_prefix}Early stop @ ep {epoch+1}", flush=True)
                break

    elapsed = time.time() - t0
    net.load_state_dict(best_state)
    best_rmse = np.sqrt(best_val_loss) * y_range
    print(f"{log_prefix}Done in {elapsed:.1f}s ({len(history)} ep). "
          f"Best val RMSE={best_rmse:.4f}", flush=True)
    return net, history, elapsed, best_val_loss


def train_dual_branch(net, X_tr_raw_n, X_tr_feat_n, Y_tr_phys,
                      X_val_raw_n, X_val_feat_n, Y_val_phys,
                      y_min=0.5, y_max=3.0,
                      batch_size=512, max_epochs=200, patience=10,
                      lr=1e-3, grad_clip=1.0, log_prefix=""):
    """Trains DualBranchATT network."""
    y_range    = y_max - y_min
    Y_tr_norm  = ((Y_tr_phys - y_min) / y_range).astype(np.float32)
    Y_val_norm = ((Y_val_phys - y_min) / y_range).astype(np.float32)

    ds_tr  = TensorDataset(torch.from_numpy(X_tr_raw_n),  torch.from_numpy(X_tr_feat_n),  torch.from_numpy(Y_tr_norm).unsqueeze(1))
    ds_val = TensorDataset(torch.from_numpy(X_val_raw_n), torch.from_numpy(X_val_feat_n), torch.from_numpy(Y_val_norm).unsqueeze(1))
    ld_tr  = DataLoader(ds_tr,  batch_size=batch_size, shuffle=True,  pin_memory=False)
    ld_val = DataLoader(ds_val, batch_size=batch_size, shuffle=False, pin_memory=False)

    net = net.to(device)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    best_val_loss, best_state, no_imp = float("inf"), copy.deepcopy(net.state_dict()), 0
    history = []
    t0 = time.time()

    for epoch in range(max_epochs):
        net.train()
        tr_sum, tr_n = 0.0, 0
        for xr, xf, y in ld_tr:
            xr, xf, y = xr.to(device), xf.to(device), y.to(device)
            opt.zero_grad()
            pred = net.forward_normalized(xr, xf)
            loss = ((pred - y) ** 2).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), grad_clip)
            opt.step()
            tr_sum += loss.item() * xr.shape[0]; tr_n += xr.shape[0]
        tr_loss = tr_sum / tr_n

        net.eval()
        val_sum, val_n = 0.0, 0
        with torch.no_grad():
            for xr, xf, y in ld_val:
                xr, xf, y = xr.to(device), xf.to(device), y.to(device)
                pred = net.forward_normalized(xr, xf)
                val_sum += ((pred - y) ** 2).sum().item(); val_n += xr.shape[0]
        val_loss = val_sum / val_n
        val_rmse = np.sqrt(val_loss) * y_range
        history.append({"epoch": epoch+1, "train_loss": tr_loss,
                         "val_loss": val_loss, "val_rmse_physical": val_rmse})

        if epoch % 10 == 0:
            print(f"{log_prefix}Ep {epoch+1:3d}: val_RMSE={val_rmse:.4f}", flush=True)

        if val_loss < best_val_loss:
            best_val_loss = val_loss; best_state = copy.deepcopy(net.state_dict()); no_imp = 0
        else:
            no_imp += 1
            if no_imp >= patience:
                print(f"{log_prefix}Early stop @ ep {epoch+1}", flush=True); break

    net.load_state_dict(best_state)
    return net, history, time.time() - t0, best_val_loss


def train_multitask(net, X_tr_n, Y_tr_phys, X_val_n, Y_val_phys,
                    loss_fn,
                    cbf_min=0.0, cbf_max=100.0, att_min=0.5, att_max=3.0,
                    batch_size=512, max_epochs=200, patience=10,
                    lr=1e-3, grad_clip=1.0, log_prefix=""):
    """Trains MultiTaskDNN."""
    cbf_range = cbf_max - cbf_min
    att_range = att_max - att_min

    cbf_tr_norm = ((Y_tr_phys[:, 0] - cbf_min) / cbf_range).astype(np.float32)
    att_tr_norm = ((Y_tr_phys[:, 1] - att_min) / att_range).astype(np.float32)
    cbf_val_norm = ((Y_val_phys[:, 0] - cbf_min) / cbf_range).astype(np.float32)
    att_val_norm = ((Y_val_phys[:, 1] - att_min) / att_range).astype(np.float32)

    ds_tr  = TensorDataset(torch.from_numpy(X_tr_n),
                           torch.from_numpy(cbf_tr_norm).unsqueeze(1),
                           torch.from_numpy(att_tr_norm).unsqueeze(1))
    ds_val = TensorDataset(torch.from_numpy(X_val_n),
                           torch.from_numpy(cbf_val_norm).unsqueeze(1),
                           torch.from_numpy(att_val_norm).unsqueeze(1))
    ld_tr  = DataLoader(ds_tr,  batch_size=batch_size, shuffle=True,  pin_memory=False)
    ld_val = DataLoader(ds_val, batch_size=batch_size, shuffle=False, pin_memory=False)

    net = net.to(device)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    best_val_att_loss, best_state, no_imp = float("inf"), copy.deepcopy(net.state_dict()), 0
    history = []
    t0 = time.time()

    for epoch in range(max_epochs):
        net.train()
        for xb, yc, ya in ld_tr:
            xb, yc, ya = xb.to(device), yc.to(device), ya.to(device)
            opt.zero_grad()
            pc, pa = net.forward(xb)
            pc_norm, pa_norm = torch.sigmoid(pc), torch.sigmoid(pa)
            total, _, _ = loss_fn(pc_norm, yc, pa_norm, ya)
            total.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), grad_clip)
            opt.step()

        net.eval()
        att_sum, cbf_sum, n_val = 0.0, 0.0, 0
        with torch.no_grad():
            for xb, yc, ya in ld_val:
                xb, yc, ya = xb.to(device), yc.to(device), ya.to(device)
                pc, pa = net.forward(xb)
                att_sum += ((torch.sigmoid(pa) - ya) ** 2).sum().item()
                cbf_sum += ((torch.sigmoid(pc) - yc) ** 2).sum().item()
                n_val   += xb.shape[0]
        val_att_loss = att_sum / n_val
        val_cbf_loss = cbf_sum / n_val
        val_att_rmse = np.sqrt(val_att_loss) * att_range
        val_cbf_rmse = np.sqrt(val_cbf_loss) * cbf_range
        history.append({"epoch": epoch+1, "val_att_loss": val_att_loss,
                         "val_cbf_loss": val_cbf_loss,
                         "val_att_rmse": val_att_rmse, "val_cbf_rmse": val_cbf_rmse})

        if epoch % 10 == 0:
            print(f"{log_prefix}Ep {epoch+1:3d}: ATT_RMSE={val_att_rmse:.4f}, CBF_RMSE={val_cbf_rmse:.4f}", flush=True)

        if val_att_loss < best_val_att_loss:
            best_val_att_loss = val_att_loss; best_state = copy.deepcopy(net.state_dict()); no_imp = 0
        else:
            no_imp += 1
            if no_imp >= patience:
                print(f"{log_prefix}Early stop @ ep {epoch+1}", flush=True); break

    net.load_state_dict(best_state)
    return net, history, time.time() - t0, best_val_att_loss

