"""
dnn_models.py — All DNN architectures for ATT optimization experiments.
Self-contained; does not import from submitted h-delm.
"""

import numpy as np
import torch
import torch.nn as nn
import copy, time

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ──────────────────────────────────────────────────────────────────
# 1. Baseline DNN-G (4×64 ELU, sigmoid-bounded output)
# ──────────────────────────────────────────────────────────────────
class DNN_G(nn.Module):
    def __init__(self, input_dim=4, n_hidden=4, n_neurons=64,
                 y_min=0.0, y_max=100.0):
        super().__init__()
        self.y_min   = float(y_min)
        self.y_max   = float(y_max)
        self.y_range = self.y_max - self.y_min

        layers = [nn.Linear(input_dim, n_neurons), nn.ELU()]
        for _ in range(n_hidden - 1):
            layers += [nn.Linear(n_neurons, n_neurons), nn.ELU()]
        self.features    = nn.Sequential(*layers)
        self.output_head = nn.Linear(n_neurons, 1)

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.output_head(self.features(x))

    def forward_normalized(self, x):
        return torch.sigmoid(self.forward(x))

    @torch.no_grad()
    def predict_physical(self, x_np, batch=10000):
        self.eval()
        N, preds = x_np.shape[0], []
        for s in range(0, N, batch):
            xb = torch.from_numpy(x_np[s:s+batch].astype(np.float32)).to(device)
            preds.append((self.y_min + self.y_range * torch.sigmoid(self.forward(xb))).squeeze(-1).cpu().numpy())
        return np.concatenate(preds)

    @torch.no_grad()
    def penultimate(self, x_np, batch=10000):
        self.eval()
        N, feats = x_np.shape[0], []
        for s in range(0, N, batch):
            xb = torch.from_numpy(x_np[s:s+batch].astype(np.float32)).to(device)
            feats.append(self.features(xb).cpu().numpy())
        return np.concatenate(feats)


# ──────────────────────────────────────────────────────────────────
# 2. Extended-input DNN-G (for temporal feature experiments C1-C3)
# ──────────────────────────────────────────────────────────────────
class DNN_Extended(nn.Module):
    def __init__(self, input_dim, n_hidden=4, n_neurons=64,
                 y_min=0.5, y_max=3.0):
        super().__init__()
        self.y_min   = float(y_min)
        self.y_max   = float(y_max)
        self.y_range = self.y_max - self.y_min

        layers = [nn.Linear(input_dim, n_neurons), nn.ELU()]
        for _ in range(n_hidden - 1):
            layers += [nn.Linear(n_neurons, n_neurons), nn.ELU()]
        self.features    = nn.Sequential(*layers)
        self.output_head = nn.Linear(n_neurons, 1)

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.output_head(self.features(x))

    def forward_normalized(self, x):
        return torch.sigmoid(self.forward(x))

    @torch.no_grad()
    def predict_physical(self, x_np, batch=10000):
        self.eval()
        N, preds = x_np.shape[0], []
        for s in range(0, N, batch):
            xb = torch.from_numpy(x_np[s:s+batch].astype(np.float32)).to(device)
            preds.append((self.y_min + self.y_range * torch.sigmoid(self.forward(xb))).squeeze(-1).cpu().numpy())
        return np.concatenate(preds)


# ──────────────────────────────────────────────────────────────────
# 3. Dual-branch ATT network (D1)
# ──────────────────────────────────────────────────────────────────
class DualBranchATT(nn.Module):
    def __init__(self, raw_dim=4, feat_dim=7, branch_neurons=64,
                 y_min=0.5, y_max=3.0):
        super().__init__()
        self.y_min   = float(y_min)
        self.y_max   = float(y_max)
        self.y_range = self.y_max - self.y_min

        self.raw_branch = nn.Sequential(
            nn.Linear(raw_dim,      branch_neurons), nn.ELU(),
            nn.Linear(branch_neurons, branch_neurons), nn.ELU(),
        )
        self.feat_branch = nn.Sequential(
            nn.Linear(feat_dim,     branch_neurons), nn.ELU(),
            nn.Linear(branch_neurons, branch_neurons), nn.ELU(),
        )
        self.head = nn.Sequential(
            nn.Linear(branch_neurons * 2, branch_neurons), nn.ELU(),
            nn.Linear(branch_neurons, 1),
        )
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                nn.init.zeros_(m.bias)

    def forward(self, x_raw, x_feat):
        h_raw  = self.raw_branch(x_raw)
        h_feat = self.feat_branch(x_feat)
        return self.head(torch.cat([h_raw, h_feat], dim=1))

    def forward_normalized(self, x_raw, x_feat):
        return torch.sigmoid(self.forward(x_raw, x_feat))

    @torch.no_grad()
    def predict_physical(self, x_raw_np, x_feat_np, batch=10000):
        self.eval()
        N, preds = x_raw_np.shape[0], []
        for s in range(0, N, batch):
            xr = torch.from_numpy(x_raw_np[s:s+batch].astype(np.float32)).to(device)
            xf = torch.from_numpy(x_feat_np[s:s+batch].astype(np.float32)).to(device)
            preds.append((self.y_min + self.y_range * torch.sigmoid(self.forward(xr, xf))).squeeze(-1).cpu().numpy())
        return np.concatenate(preds)


# ──────────────────────────────────────────────────────────────────
# 4. Shared-backbone multi-task (F1)
# ──────────────────────────────────────────────────────────────────
class MultiTaskDNN(nn.Module):
    def __init__(self, input_dim=4, n_shared=3, n_neurons=64):
        super().__init__()
        layers = [nn.Linear(input_dim, n_neurons), nn.ELU()]
        for _ in range(n_shared - 1):
            layers += [nn.Linear(n_neurons, n_neurons), nn.ELU()]
        self.backbone = nn.Sequential(*layers)

        self.cbf_head = nn.Sequential(nn.Linear(n_neurons, n_neurons), nn.ELU(), nn.Linear(n_neurons, 1))
        self.att_head = nn.Sequential(nn.Linear(n_neurons, n_neurons), nn.ELU(), nn.Linear(n_neurons, 1))

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                nn.init.zeros_(m.bias)

    def forward(self, x):
        h = self.backbone(x)
        return self.cbf_head(h), self.att_head(h)

    @torch.no_grad()
    def predict_physical(self, x_np,
                         cbf_min=0.0, cbf_max=100.0,
                         att_min=0.5, att_max=3.0, batch=10000):
        self.eval()
        N = x_np.shape[0]
        cbf_preds, att_preds = [], []
        for s in range(0, N, batch):
            xb = torch.from_numpy(x_np[s:s+batch].astype(np.float32)).to(device)
            z_cbf, z_att = self.forward(xb)
            cbf_preds.append((cbf_min + (cbf_max - cbf_min) * torch.sigmoid(z_cbf)).squeeze(-1).cpu().numpy())
            att_preds.append((att_min + (att_max - att_min) * torch.sigmoid(z_att)).squeeze(-1).cpu().numpy())
        return np.concatenate(cbf_preds), np.concatenate(att_preds)

