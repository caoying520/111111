# -*- coding: utf-8 -*-
"""
Activity regression from scratch

ESM2 + MolFormer pretrained embeddings

Name-grouped train/val/test splits supplied as idx txt files

Activity target: log1p(Activity)

Concentrations: nM / mM -> mol/L -> log10 -> train-set z-score

Keeps zero and non-zero samples; pure regression, no ranking/classification

Non-zero samples are up-weighted (POS_WEIGHT) to counter zero-inflation
"""

import os
import random
import pickle
import copy
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from scipy.stats import pearsonr, spearmanr


# ============================================================
# Paths and configuration: check these before running
# ============================================================

BASE_DIR = "/data/caoying/softwares/酶R2/enzyme_交接20260609/微调/KRD/13K"

CSV_PATH = os.path.join(BASE_DIR, "13k_std.csv")
ESM_PKL = os.path.join(BASE_DIR, "ESM_144KRD2.pkl")
MOL_PKL = os.path.join(BASE_DIR, "SM96_std.pkl")

SPLIT_DIR = os.path.join(BASE_DIR, "split_Activity_enz")
TRAIN_TXT = os.path.join(SPLIT_DIR, "train.txt")
VAL_TXT = os.path.join(SPLIT_DIR, "val.txt")
TEST_TXT = os.path.join(SPLIT_DIR, "test.txt")

model_name = "model_Activity_regression_v2"
model_dir = "/data/caoying/softwares/酶R2/enzyme_交接20260609/微调/KRD/13K/重新训练/model_浓度/权重为2.5_16_64_trans"
OUT_DIR = os.path.join(model_dir, model_name)

os.makedirs(OUT_DIR, exist_ok=True)

SEED = 123
BATCH_SIZE = 64
NUM_WORKERS = 4
EPOCHS = 300
LR = 1e-5
# Generalization tweak: stronger weight decay (was 1e-4).
WEIGHT_DECAY = 1e-3
# Generalization tweak: stronger dropout (was 0.20).
DROPOUT = 0.40
PATIENCE = 30
MIN_DELTA = 1e-5
SMOOTH_L1_BETA = 0.20

# ~69% of Activity labels are exactly 0, so an unweighted loss collapses toward
# predicting 0. Up-weight non-zero samples; 2.23 would balance the two groups,
# values above that push the model to fit the non-zero magnitudes harder.
POS_WEIGHT = 2.5

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Set these explicitly if your CSV uses different concentration headers.
# The script also tries common aliases automatically.
SM_COL = None
ENZ_COL = None

LABEL_COL = "Activity"
ID_COL = "idx"
ENZYME_COL = "Name"
SMILES_COL = "SM"

# Concentration unit in the CSV. Set explicitly if automatic detection is wrong.
# Allowed: "nM", "uM", "mM", "M"
SM_UNIT = "mM"
ENZ_UNIT = "nM"


# ============================================================
# Reproducibility and helpers
# ============================================================

def set_seed(seed=123):
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def read_ids(path):
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Split file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return set(line.strip() for line in f if line.strip())


def find_column(df, explicit, candidates, description):
    if explicit is not None:
        if explicit not in df.columns:
            raise KeyError(f"{description} column '{explicit}' not found. CSV columns: {list(df.columns)}")
        return explicit
    for c in candidates:
        if c in df.columns:
            return c
    raise KeyError(
        f"Cannot identify {description} column. Please set it manually. "
        f"Tried {candidates}. Available columns: {list(df.columns)}"
    )


def concentration_to_molar(values, unit):
    values = pd.to_numeric(values, errors="coerce").fillna(0.0).astype(float)
    factors = {"M": 1.0, "mM": 1e-3, "uM": 1e-6, "μM": 1e-6, "nM": 1e-9}
    if unit not in factors:
        raise ValueError(f"Unsupported concentration unit: {unit}")
    return values.clip(lower=0.0) * factors[unit]


def safe_corr(y, p, method="pearson"):
    if len(y) < 2 or np.std(y) < 1e-12 or np.std(p) < 1e-12:
        return float("nan")
    if method == "pearson":
        return float(pearsonr(y, p)[0])
    return float(spearmanr(y, p)[0])


def get_esm_item(esm_dict, key):
    key = str(key)
    if key not in esm_dict:
        raise KeyError(f"ESM embedding missing for Name={key}")
    item = esm_dict[key]
    if isinstance(item, dict):
        emb = item.get("emb", item.get("embedding", item.get("features")))
        mask = item.get("mask")
    elif isinstance(item, tuple):
        emb, mask = item[0], item[1]
    else:
        emb, mask = item, None
    emb = torch.as_tensor(emb, dtype=torch.float32)
    if emb.ndim != 2:
        raise ValueError(f"ESM embedding for {key} must be [L,D], got {tuple(emb.shape)}")
    if mask is None:
        mask = torch.ones(emb.shape[0], dtype=torch.long)
    else:
        mask = torch.as_tensor(mask).long().reshape(-1)
    L = min(emb.shape[0], mask.shape[0])
    return emb[:L], mask[:L]


def get_mol_item(mol_dict, smiles):
    key = str(smiles)
    if key not in mol_dict:
        raise KeyError(f"MolFormer feature missing for SM={key}")
    item = mol_dict[key]
    if isinstance(item, dict):
        item = item.get("emb", item.get("embedding", item.get("features")))
    feat = torch.as_tensor(item, dtype=torch.float32).reshape(-1)
    return feat


# ============================================================
# Dataset and variable-length ESM collate
# ============================================================

class ActivityDataset(Dataset):
    def __init__(self, df, esm_dict, mol_dict):
        self.df = df.reset_index(drop=True)
        self.esm_dict = esm_dict
        self.mol_dict = mol_dict

        self.names = self.df[ENZYME_COL].astype(str).tolist()
        self.smiles = self.df[SMILES_COL].astype(str).tolist()
        self.y = self.df["y_log"].astype(float).to_numpy()
        self.sm_conc = self.df["SM_norm"].astype(float).to_numpy()
        self.enz_conc = self.df["ENZ_norm"].astype(float).to_numpy()

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        emb, mask = get_esm_item(self.esm_dict, self.names[i])
        mol = get_mol_item(self.mol_dict, self.smiles[i])
        return (
            emb, mask, mol,
            torch.tensor([self.sm_conc[i]], dtype=torch.float32),
            torch.tensor([self.enz_conc[i]], dtype=torch.float32),
            torch.tensor(self.y[i], dtype=torch.float32)
        )


def collate_fn(batch):
    embs, masks, mols, sms, enzs, ys = zip(*batch)
    max_len = max(x.shape[0] for x in embs)
    esm_dim = embs[0].shape[1]
    padded_embs = torch.zeros(len(batch), max_len, esm_dim, dtype=torch.float32)
    padded_masks = torch.zeros(len(batch), max_len, dtype=torch.bool)

    for i, (emb, mask) in enumerate(zip(embs, masks)):
        L = min(emb.shape[0], mask.shape[0], max_len)
        padded_embs[i, :L] = emb[:L]
        padded_masks[i, :L] = mask[:L].bool()

    return (
        padded_embs,
        padded_masks,
        torch.stack(mols),
        torch.stack(sms),
        torch.stack(enzs),
        torch.stack(ys)
    )


# ============================================================
# Model
# ============================================================

# class ActivityRegressor(nn.Module):
#     def __init__(self, esm_dim=1280, mol_dim=768, dropout=0.2):
#         super().__init__()

#         self.esm_proj = nn.Sequential(
#             nn.Linear(esm_dim, 512),
#             nn.LayerNorm(512),
#             nn.GELU(),
#             nn.Dropout(dropout),
#             nn.Linear(512, 256),   #(512, 256)
#             nn.LayerNorm(256),
#             nn.GELU()
#         )
        

#         self.mol_proj = nn.Sequential(
#             nn.Linear(mol_dim, 512),
#             nn.LayerNorm(512),
#             nn.GELU(),
#             nn.Dropout(dropout),
#             nn.Linear(512, 256),
#             nn.LayerNorm(256),
#             nn.GELU()
#         )

#         self.sm_proj = nn.Sequential(
#             nn.Linear(1, 64),  #(1, 16)
#             nn.GELU(),
#             nn.Linear(64, 64),   #(64, 64),
#             nn.GELU()
#         )
#         self.enz_proj = nn.Sequential(
#             nn.Linear(1, 64),
#             nn.GELU(),
#             nn.Linear(64, 64),
#             nn.GELU()
#         )

#         # 256 + 256 + 256(product) + 256(abs-difference) + 16 + 16 = 1056
#         self.fusion = nn.Sequential(
#             nn.Linear(1152, 256),
#             nn.LayerNorm(256),
#             nn.GELU(),
#             nn.Dropout(dropout),
#             nn.Linear(256, 128),
#             nn.LayerNorm(128),
#             nn.GELU(),
#             nn.Dropout(dropout),
#             nn.Linear(128, 1)
#         )

#     def forward(self, esm_emb, esm_mask, mol_feat, sm_conc, enz_conc):
#         # Masked mean pooling: ignore padding tokens.
#         esm_token = self.esm_proj(esm_emb)
#         mask = esm_mask.unsqueeze(-1).to(esm_token.dtype)
#         esm_pool = (esm_token * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)

#         mol = self.mol_proj(mol_feat)
#         sm = self.sm_proj(sm_conc)
#         enz = self.enz_proj(enz_conc)

#         interaction_mul = esm_pool * mol  #交互，256+256
#         interaction_abs = torch.abs(esm_pool - mol)
         
#          #256 + 256 + 256(product) + 256(abs-difference) + 16 + 16 = 1056
#         fused = torch.cat(
#             [esm_pool, mol, interaction_mul, interaction_abs, sm, enz],
#             dim=-1
#         )
#         return self.fusion(fused).squeeze(-1)
class ActivityRegressor(nn.Module):
    def __init__(self, esm_dim=1280, mol_dim=768, dropout=0.1, hidden_dim=256):
        super().__init__()
        self.esm_proj = nn.Sequential(nn.Linear(esm_dim, 512), nn.ReLU(), nn.Dropout(dropout), nn.Linear(512, 256))
        self.mol_proj = nn.Sequential(nn.Linear(mol_dim, 512), nn.ReLU(), nn.Dropout(dropout), nn.Linear(512, 256))
        layer = nn.TransformerEncoderLayer(d_model=256, nhead=8, dim_feedforward=512, dropout=dropout, batch_first=True)
        self.esm_encoder = nn.TransformerEncoder(layer, num_layers=2, enable_nested_tensor=False)
        # 浓度分支降维：1 -> 64 -> 64（原为 128），微调集浓度域偏移大、组内信号弱，降低其表达容量
        self.sm_proj = nn.Sequential(nn.Linear(1, 64), nn.ReLU(), nn.Linear(64, 64), nn.LayerNorm(64))
        self.enz_proj = nn.Sequential(nn.Linear(1, 64), nn.ReLU(), nn.Linear(64, 64), nn.LayerNorm(64))
        #256(esm_pooled) + 64(enz) + 256(mol) + 64(sm) = 640
        self.fc1, self.bn1 = nn.Linear(640, hidden_dim), nn.BatchNorm1d(hidden_dim)
        self.fc2, self.bn2 = nn.Linear(hidden_dim, hidden_dim), nn.BatchNorm1d(hidden_dim)
        self.fc3, self.bn3 = nn.Linear(hidden_dim, hidden_dim // 2), nn.BatchNorm1d(hidden_dim // 2)
        self.fc4, self.dropout = nn.Linear(hidden_dim // 2, 1), nn.Dropout(0.2)

    def forward(self, esm, mask, mol, sm, enz):
        x = self.esm_proj(esm)
        x = self.esm_encoder(x, src_key_padding_mask=~mask)
        m = mask.unsqueeze(-1).float()
        pooled = (x * m).sum(1) / m.sum(1).clamp_min(1e-8)
        x = torch.cat([pooled, self.enz_proj(enz), self.mol_proj(mol), self.sm_proj(sm)], dim=-1)
        x = F.relu(self.bn1(self.fc1(x)))
        residual = x
        x = self.dropout(F.relu(self.bn2(self.fc2(x)))) + residual
        x = F.relu(self.bn3(self.fc3(x)))
        return self.fc4(x).squeeze(-1)


# ============================================================
# Evaluation
# ============================================================

@torch.no_grad()
def evaluate(model, loader, device, loss_fn=None):
    model.eval()
    pred_log_all, true_log_all = [], []
    total_loss, n_batches = 0.0, 0

    for esm, mask, mol, sm, enz, y_log in loader:
        esm, mask = esm.to(device), mask.to(device)
        mol, sm, enz = mol.to(device), sm.to(device), enz.to(device)
        y_log = y_log.to(device)

        pred_log = model(esm, mask, mol, sm, enz)
        if loss_fn is not None:
            total_loss += loss_fn(pred_log, y_log).item()
            n_batches += 1

        pred_log_all.extend(pred_log.detach().cpu().numpy().tolist())
        true_log_all.extend(y_log.detach().cpu().numpy().tolist())

    pred_log = np.asarray(pred_log_all, dtype=float)
    true_log = np.asarray(true_log_all, dtype=float)

    # Report metrics on the original Activity scale.
    y_true = np.expm1(true_log).clip(min=0.0)
    y_pred = np.expm1(pred_log).clip(min=0.0)

    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred) if len(y_true) > 1 else float("nan")
    pearson = safe_corr(y_true, y_pred, "pearson")
    spearman = safe_corr(y_true, y_pred, "spearman")
    log_mae = mean_absolute_error(true_log, pred_log)
    log_rmse = np.sqrt(mean_squared_error(true_log, pred_log))

    # Activity == 0 exactly when y_true == 0, so the mask is built directly
    # from the target without extra bookkeeping.
    zero_mask = y_true <= 0.0
    nonzero_mask = ~zero_mask
    zero_mae = (
        float(np.mean(np.abs(y_true[zero_mask] - y_pred[zero_mask])))
        if zero_mask.any() else float("nan")
    )
    nonzero_mae = (
        float(np.mean(np.abs(y_true[nonzero_mask] - y_pred[nonzero_mask])))
        if nonzero_mask.any() else float("nan")
    )

    return {
        "loss": total_loss / max(n_batches, 1),
        "rmse": float(rmse),
        "mae": float(mae),
        "r2": float(r2),
        "pearson": pearson,
        "spearman": spearman,
        "log_mae": float(log_mae),
        "log_rmse": float(log_rmse),
        "zero_mae": zero_mae,
        "nonzero_mae": nonzero_mae,
        "y_true": y_true,
        "y_pred": y_pred,
    }


def weighted_smooth_l1(pred_log, target_log, beta=SMOOTH_L1_BETA, pos_weight=POS_WEIGHT):
    """Weighted SmoothL1: non-zero targets are up-weighted by pos_weight.

    target_log > 0 exactly when Activity > 0, so the mask is
    built directly from the target without extra bookkeeping.
    """
    err = F.smooth_l1_loss(pred_log, target_log, beta=beta, reduction="none")
    weights = torch.where(
        target_log > 0.0,
        torch.full_like(target_log, pos_weight),
        torch.ones_like(target_log),
    )
    return (err * weights).sum() / weights.sum()


def train_model(model, train_loader, val_loader, device):
    loss_fn = weighted_smooth_l1
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=8, min_lr=1e-6
    )

    best_val = float("inf")
    best_epoch = 0
    bad_epochs = 0
    best_path = os.path.join(OUT_DIR, "best_model.pth")
    history = []

    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_loss_sum, train_batches = 0.0, 0

        for esm, mask, mol, sm, enz, y_log in train_loader:
            esm, mask = esm.to(device), mask.to(device)
            mol, sm, enz = mol.to(device), sm.to(device), enz.to(device)
            y_log = y_log.to(device)

            optimizer.zero_grad(set_to_none=True)
            pred_log = model(esm, mask, mol, sm, enz)
            loss = loss_fn(pred_log, y_log)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            train_loss_sum += loss.item()
            train_batches += 1

        train_loss = train_loss_sum / max(train_batches, 1)
        val_metrics = evaluate(model, val_loader, device, loss_fn)

        # Monitor the weighted validation loss so the early-stopping criterion
        # matches the value that is printed (previously log_mae was used here).
        val_monitor = val_metrics["loss"]
        scheduler.step(val_monitor)

        lr_now = optimizer.param_groups[0]["lr"]
        print(
            f"Epoch {epoch:03d}/{EPOCHS} | "
            f"TrainLoss={train_loss:.5f} | ValLoss={val_metrics['loss']:.5f} | "
            f"Val logMAE={val_metrics['log_mae']:.5f} | "
            f"Val RMSE={val_metrics['rmse']:.5f} | "
            f"Val MAE={val_metrics['mae']:.5f} | "
            f"Val nzMAE={val_metrics['nonzero_mae']:.5f} | "
            f"Val zeroMAE={val_metrics['zero_mae']:.5f} | "
            f"Val R2={val_metrics['r2']:.4f} | "
            f"Pearson={val_metrics['pearson']:.4f} | "
            f"LR={lr_now:.2e}"
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_metrics["loss"],
            "val_log_mae": val_metrics["log_mae"],
            "val_rmse": val_metrics["rmse"],
            "val_mae": val_metrics["mae"],
            "val_zero_mae": val_metrics["zero_mae"],
            "val_nonzero_mae": val_metrics["nonzero_mae"],
            "val_r2": val_metrics["r2"],
            "val_pearson": val_metrics["pearson"],
            "val_spearman": val_metrics["spearman"],
        })

        # Select model by the weighted validation loss, not test performance.
        if val_monitor < best_val - MIN_DELTA:
            best_val = val_monitor
            best_epoch = epoch
            bad_epochs = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch,
                    "val_loss": best_val,
                },
                best_path,
            )
        else:
            bad_epochs += 1
            if bad_epochs >= PATIENCE:
                print(f"Early stopping at epoch {epoch}; best epoch={best_epoch}")
                break

    pd.DataFrame(history).to_csv(
        os.path.join(OUT_DIR, "training_history.csv"), index=False
    )
    print(f"Best model: {best_path} | epoch={best_epoch} | val loss={best_val:.6f}")
    return best_path


# ============================================================
# Main
# ============================================================

def main():
    set_seed(SEED)
    print("Device:", DEVICE)

    # Load precomputed features.
    for p in [CSV_PATH, ESM_PKL, MOL_PKL, TRAIN_TXT, VAL_TXT, TEST_TXT]:
        if not os.path.isfile(p):
            raise FileNotFoundError(f"Required file not found: {p}")

    print("Loading ESM features...")
    with open(ESM_PKL, "rb") as f:
        esm_dict = pickle.load(f)
    print("Loading MolFormer features...")
    with open(MOL_PKL, "rb") as f:
        mol_dict = pickle.load(f)
    print(f"ESM entries={len(esm_dict)} | MolFormer entries={len(mol_dict)}")

    # Read CSV and split by idx. The txt files must contain CSV idx values.
    df = pd.read_csv(CSV_PATH, dtype={ID_COL: str})
    required = [ID_COL, ENZYME_COL, SMILES_COL, LABEL_COL]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise KeyError(f"CSV missing required columns: {missing}; found={list(df.columns)}")

    df[ID_COL] = df[ID_COL].astype(str).str.strip()
    df[ENZYME_COL] = df[ENZYME_COL].astype(str)
    df[SMILES_COL] = df[SMILES_COL].astype(str)
    df[LABEL_COL] = pd.to_numeric(df[LABEL_COL], errors="coerce")
    df = df.dropna(subset=[ID_COL, ENZYME_COL, SMILES_COL, LABEL_COL]).copy()
    df[LABEL_COL] = df[LABEL_COL].clip(lower=0.0)

    train_ids = read_ids(TRAIN_TXT)
    val_ids = read_ids(VAL_TXT)
    test_ids = read_ids(TEST_TXT)

    # Check split leakage at the enzyme level.
    train_df = df[df[ID_COL].isin(train_ids)].copy()
    val_df = df[df[ID_COL].isin(val_ids)].copy()
    test_df = df[df[ID_COL].isin(test_ids)].copy()

    if min(len(train_df), len(val_df), len(test_df)) == 0:
        raise ValueError(
            "At least one split is empty. Check whether txt files contain idx values "
            "matching the CSV idx column."
        )

    name_sets = [
        set(train_df[ENZYME_COL]), set(val_df[ENZYME_COL]), set(test_df[ENZYME_COL])
    ]
    if name_sets[0] & name_sets[1] or name_sets[0] & name_sets[2] or name_sets[1] & name_sets[2]:
        raise ValueError("Name leakage detected: the same enzyme Name occurs in multiple splits.")

    print(
        f"Split sizes: train={len(train_df)}, val={len(val_df)}, test={len(test_df)} | "
        f"enzymes={len(name_sets[0])}/{len(name_sets[1])}/{len(name_sets[2])}"
    )

    # Detect concentration columns.
    sm_col = find_column(
        df, SM_COL,
        ["SM loading (mM)", "SM Loading (mM)", "Substrate loading (mM)",
         "Substrate Loading (mM)", "SM Loading(mM)", "底物浓度(mM)",
         "底物浓度", "SM loading (nM)", "SM Loading (nM)"],
        "substrate concentration"
    )
    enz_col = find_column(
        df, ENZ_COL,
        ["Enzyme Loading(nM)", "Enzyme Loading (nM)", "Enzyme loading (nM)",
         "Enzyme concentration (nM)", "酶浓度(nM)", "酶浓度",
         "Enzyme Loading (mM)", "Enzyme loading (mM)", "Enzyme Loading(mM)"],
        "enzyme concentration"
    )
    print(f"Concentration columns: substrate='{sm_col}' ({SM_UNIT}), enzyme='{enz_col}' ({ENZ_UNIT})")

    # Convert to mol/L. Log10 is suitable for concentration spanning orders of magnitude.
    for d in [train_df, val_df, test_df]:
        d["_SM_M"] = concentration_to_molar(d[sm_col], SM_UNIT)
        d["_ENZ_M"] = concentration_to_molar(d[enz_col], ENZ_UNIT)

    # Zero concentration is invalid for log10; use a tiny positive floor.
    for d in [train_df, val_df, test_df]:
        d["_SM_LOG"] = np.log10(d["_SM_M"].clip(lower=1e-15))
        d["_ENZ_LOG"] = np.log10(d["_ENZ_M"].clip(lower=1e-15))

    sm_mean = float(train_df["_SM_LOG"].mean())
    sm_std = float(train_df["_SM_LOG"].std())
    enz_mean = float(train_df["_ENZ_LOG"].mean())
    enz_std = float(train_df["_ENZ_LOG"].std())

    # If a concentration is constant in training, map it to zero.
    sm_std = sm_std if np.isfinite(sm_std) and sm_std > 1e-8 else 1.0
    enz_std = enz_std if np.isfinite(enz_std) and enz_std > 1e-8 else 1.0

    for d in [train_df, val_df, test_df]:
        d["SM_norm"] = (d["_SM_LOG"] - sm_mean) / sm_std
        d["ENZ_norm"] = (d["_ENZ_LOG"] - enz_mean) / enz_std
        d["y_log"] = np.log1p(d[LABEL_COL].astype(float))

    print(f"SM log10(M) train mean/std: {sm_mean:.6f}/{sm_std:.6f}")
    print(f"ENZ log10(M) train mean/std: {enz_mean:.6f}/{enz_std:.6f}")

    # Print label distribution for every split.
    for name, d in [("Train", train_df), ("Val", val_df), ("Test", test_df)]:
        y = d[LABEL_COL].to_numpy(dtype=float)
        print(
            f"{name}: n={len(y)}, zero={np.sum(y == 0)} ({np.mean(y == 0):.2%}), "
            f"nonzero={np.sum(y > 0)}, mean={np.mean(y):.4f}, "
            f"std={np.std(y):.4f}, max={np.max(y):.4f}"
        )

    # Verify feature dimensions using one sample.
    esm_example, _ = get_esm_item(esm_dict, train_df.iloc[0][ENZYME_COL])
    mol_example = get_mol_item(mol_dict, train_df.iloc[0][SMILES_COL])
    esm_dim = int(esm_example.shape[-1])
    mol_dim = int(mol_example.numel())
    print(f"Detected feature dimensions: ESM={esm_dim}, MolFormer={mol_dim}")

    train_set = ActivityDataset(train_df, esm_dict, mol_dict)
    val_set = ActivityDataset(val_df, esm_dict, mol_dict)
    test_set = ActivityDataset(test_df, esm_dict, mol_dict)

    train_loader = DataLoader(
        train_set, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=NUM_WORKERS, pin_memory=(DEVICE == "cuda"),
        collate_fn=collate_fn, drop_last=False
    )
    val_loader = DataLoader(
        val_set, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=(DEVICE == "cuda"),
        collate_fn=collate_fn
    )
    test_loader = DataLoader(
        test_set, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=(DEVICE == "cuda"),
        collate_fn=collate_fn
    )

    model = ActivityRegressor(
        esm_dim=esm_dim, mol_dim=mol_dim, dropout=DROPOUT
    ).to(DEVICE)

    print(model)
    best_path = train_model(model, train_loader, val_loader, DEVICE)

    # Test is evaluated exactly once after model selection.
    checkpoint = torch.load(best_path, map_location=DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_metrics = evaluate(model, test_loader, DEVICE)

    print("\n========== FINAL TEST ==========")
    for k in ["rmse", "mae", "r2", "pearson", "spearman",
              "log_mae", "log_rmse", "zero_mae", "nonzero_mae"]:
        print(f"{k:>12s}: {test_metrics[k]:.6f}")

    # Save test predictions with original idx / enzyme / substrate / true / predicted.
    pred_df = test_df[[ID_COL, ENZYME_COL, SMILES_COL, LABEL_COL]].reset_index(drop=True).copy()
    pred_df["Activity_pred"] = test_metrics["y_pred"]
    pred_df.to_csv(os.path.join(OUT_DIR, "test_predictions.csv"), index=False)

    with open(os.path.join(OUT_DIR, "concentration_normalization.pkl"), "wb") as f:
        pickle.dump({
            "SM_COL": sm_col, "ENZ_COL": enz_col,
            "SM_UNIT": SM_UNIT, "ENZ_UNIT": ENZ_UNIT,
            "SM_LOG10_M_MEAN": sm_mean, "SM_LOG10_M_STD": sm_std,
            "ENZ_LOG10_M_MEAN": enz_mean, "ENZ_LOG10_M_STD": enz_std
        }, f)

    print(f"\nAll outputs saved to: {OUT_DIR}")


if __name__ == "__main__":
    main()
# -*- coding: utf-8 -*-
"""
Activity regression from scratch

ESM2 + MolFormer pretrained embeddings

Name-grouped train/val/test splits supplied as idx txt files

Activity target: log1p(Activity)

Concentrations: nM / mM -> mol/L -> log10 -> train-set z-score

Keeps zero and non-zero samples; pure regression, no ranking/classification

Non-zero samples are up-weighted (POS_WEIGHT) to counter zero-inflation
"""

import os
import random
import pickle
import copy
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from scipy.stats import pearsonr, spearmanr


# ============================================================
# Paths and configuration: check these before running
# ============================================================

BASE_DIR = "/data/caoying/softwares/酶R2/enzyme_交接20260609/微调/KRD/13K"

CSV_PATH = os.path.join(BASE_DIR, "13k_std.csv")
ESM_PKL = os.path.join(BASE_DIR, "ESM_144KRD2.pkl")
MOL_PKL = os.path.join(BASE_DIR, "SM96_std.pkl")

SPLIT_DIR = os.path.join(BASE_DIR, "split_Activity_enz")
TRAIN_TXT = os.path.join(SPLIT_DIR, "train.txt")
VAL_TXT = os.path.join(SPLIT_DIR, "val.txt")
TEST_TXT = os.path.join(SPLIT_DIR, "test.txt")

model_name = "model_Activity_regression_v2"
model_dir = "/data/caoying/softwares/酶R2/enzyme_交接20260609/微调/KRD/13K/重新训练/model_浓度/权重为2.5_16_64_trans"
OUT_DIR = os.path.join(model_dir, model_name)

os.makedirs(OUT_DIR, exist_ok=True)

SEED = 123
BATCH_SIZE = 64
NUM_WORKERS = 4
EPOCHS = 300
LR = 1e-5
# Generalization tweak: stronger weight decay (was 1e-4).
WEIGHT_DECAY = 1e-3
# Generalization tweak: stronger dropout (was 0.20).
DROPOUT = 0.40
PATIENCE = 30
MIN_DELTA = 1e-5
SMOOTH_L1_BETA = 0.20

# ~69% of Activity labels are exactly 0, so an unweighted loss collapses toward
# predicting 0. Up-weight non-zero samples; 2.23 would balance the two groups,
# values above that push the model to fit the non-zero magnitudes harder.
POS_WEIGHT = 2.5

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Set these explicitly if your CSV uses different concentration headers.
# The script also tries common aliases automatically.
SM_COL = None
ENZ_COL = None

LABEL_COL = "Activity"
ID_COL = "idx"
ENZYME_COL = "Name"
SMILES_COL = "SM"

# Concentration unit in the CSV. Set explicitly if automatic detection is wrong.
# Allowed: "nM", "uM", "mM", "M"
SM_UNIT = "mM"
ENZ_UNIT = "nM"


# ============================================================
# Reproducibility and helpers
# ============================================================

def set_seed(seed=123):
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def read_ids(path):
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Split file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return set(line.strip() for line in f if line.strip())


def find_column(df, explicit, candidates, description):
    if explicit is not None:
        if explicit not in df.columns:
            raise KeyError(f"{description} column '{explicit}' not found. CSV columns: {list(df.columns)}")
        return explicit
    for c in candidates:
        if c in df.columns:
            return c
    raise KeyError(
        f"Cannot identify {description} column. Please set it manually. "
        f"Tried {candidates}. Available columns: {list(df.columns)}"
    )


def concentration_to_molar(values, unit):
    values = pd.to_numeric(values, errors="coerce").fillna(0.0).astype(float)
    factors = {"M": 1.0, "mM": 1e-3, "uM": 1e-6, "μM": 1e-6, "nM": 1e-9}
    if unit not in factors:
        raise ValueError(f"Unsupported concentration unit: {unit}")
    return values.clip(lower=0.0) * factors[unit]


def safe_corr(y, p, method="pearson"):
    if len(y) < 2 or np.std(y) < 1e-12 or np.std(p) < 1e-12:
        return float("nan")
    if method == "pearson":
        return float(pearsonr(y, p)[0])
    return float(spearmanr(y, p)[0])


def get_esm_item(esm_dict, key):
    key = str(key)
    if key not in esm_dict:
        raise KeyError(f"ESM embedding missing for Name={key}")
    item = esm_dict[key]
    if isinstance(item, dict):
        emb = item.get("emb", item.get("embedding", item.get("features")))
        mask = item.get("mask")
    elif isinstance(item, tuple):
        emb, mask = item[0], item[1]
    else:
        emb, mask = item, None
    emb = torch.as_tensor(emb, dtype=torch.float32)
    if emb.ndim != 2:
        raise ValueError(f"ESM embedding for {key} must be [L,D], got {tuple(emb.shape)}")
    if mask is None:
        mask = torch.ones(emb.shape[0], dtype=torch.long)
    else:
        mask = torch.as_tensor(mask).long().reshape(-1)
    L = min(emb.shape[0], mask.shape[0])
    return emb[:L], mask[:L]


def get_mol_item(mol_dict, smiles):
    key = str(smiles)
    if key not in mol_dict:
        raise KeyError(f"MolFormer feature missing for SM={key}")
    item = mol_dict[key]
    if isinstance(item, dict):
        item = item.get("emb", item.get("embedding", item.get("features")))
    feat = torch.as_tensor(item, dtype=torch.float32).reshape(-1)
    return feat


# ============================================================
# Dataset and variable-length ESM collate
# ============================================================

class ActivityDataset(Dataset):
    def __init__(self, df, esm_dict, mol_dict):
        self.df = df.reset_index(drop=True)
        self.esm_dict = esm_dict
        self.mol_dict = mol_dict

        self.names = self.df[ENZYME_COL].astype(str).tolist()
        self.smiles = self.df[SMILES_COL].astype(str).tolist()
        self.y = self.df["y_log"].astype(float).to_numpy()
        self.sm_conc = self.df["SM_norm"].astype(float).to_numpy()
        self.enz_conc = self.df["ENZ_norm"].astype(float).to_numpy()

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        emb, mask = get_esm_item(self.esm_dict, self.names[i])
        mol = get_mol_item(self.mol_dict, self.smiles[i])
        return (
            emb, mask, mol,
            torch.tensor([self.sm_conc[i]], dtype=torch.float32),
            torch.tensor([self.enz_conc[i]], dtype=torch.float32),
            torch.tensor(self.y[i], dtype=torch.float32)
        )


def collate_fn(batch):
    embs, masks, mols, sms, enzs, ys = zip(*batch)
    max_len = max(x.shape[0] for x in embs)
    esm_dim = embs[0].shape[1]
    padded_embs = torch.zeros(len(batch), max_len, esm_dim, dtype=torch.float32)
    padded_masks = torch.zeros(len(batch), max_len, dtype=torch.bool)

    for i, (emb, mask) in enumerate(zip(embs, masks)):
        L = min(emb.shape[0], mask.shape[0], max_len)
        padded_embs[i, :L] = emb[:L]
        padded_masks[i, :L] = mask[:L].bool()

    return (
        padded_embs,
        padded_masks,
        torch.stack(mols),
        torch.stack(sms),
        torch.stack(enzs),
        torch.stack(ys)
    )


# ============================================================
# Model
# ============================================================

# class ActivityRegressor(nn.Module):
#     def __init__(self, esm_dim=1280, mol_dim=768, dropout=0.2):
#         super().__init__()

#         self.esm_proj = nn.Sequential(
#             nn.Linear(esm_dim, 512),
#             nn.LayerNorm(512),
#             nn.GELU(),
#             nn.Dropout(dropout),
#             nn.Linear(512, 256),   #(512, 256)
#             nn.LayerNorm(256),
#             nn.GELU()
#         )
        

#         self.mol_proj = nn.Sequential(
#             nn.Linear(mol_dim, 512),
#             nn.LayerNorm(512),
#             nn.GELU(),
#             nn.Dropout(dropout),
#             nn.Linear(512, 256),
#             nn.LayerNorm(256),
#             nn.GELU()
#         )

#         self.sm_proj = nn.Sequential(
#             nn.Linear(1, 64),  #(1, 16)
#             nn.GELU(),
#             nn.Linear(64, 64),   #(64, 64),
#             nn.GELU()
#         )
#         self.enz_proj = nn.Sequential(
#             nn.Linear(1, 64),
#             nn.GELU(),
#             nn.Linear(64, 64),
#             nn.GELU()
#         )

#         # 256 + 256 + 256(product) + 256(abs-difference) + 16 + 16 = 1056
#         self.fusion = nn.Sequential(
#             nn.Linear(1152, 256),
#             nn.LayerNorm(256),
#             nn.GELU(),
#             nn.Dropout(dropout),
#             nn.Linear(256, 128),
#             nn.LayerNorm(128),
#             nn.GELU(),
#             nn.Dropout(dropout),
#             nn.Linear(128, 1)
#         )

#     def forward(self, esm_emb, esm_mask, mol_feat, sm_conc, enz_conc):
#         # Masked mean pooling: ignore padding tokens.
#         esm_token = self.esm_proj(esm_emb)
#         mask = esm_mask.unsqueeze(-1).to(esm_token.dtype)
#         esm_pool = (esm_token * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)

#         mol = self.mol_proj(mol_feat)
#         sm = self.sm_proj(sm_conc)
#         enz = self.enz_proj(enz_conc)

#         interaction_mul = esm_pool * mol  #交互，256+256
#         interaction_abs = torch.abs(esm_pool - mol)
         
#          #256 + 256 + 256(product) + 256(abs-difference) + 16 + 16 = 1056
#         fused = torch.cat(
#             [esm_pool, mol, interaction_mul, interaction_abs, sm, enz],
#             dim=-1
#         )
#         return self.fusion(fused).squeeze(-1)
class ActivityRegressor(nn.Module):
    def __init__(self, esm_dim=1280, mol_dim=768, dropout=0.1, hidden_dim=256):
        super().__init__()
        self.esm_proj = nn.Sequential(nn.Linear(esm_dim, 512), nn.ReLU(), nn.Dropout(dropout), nn.Linear(512, 256))
        self.mol_proj = nn.Sequential(nn.Linear(mol_dim, 512), nn.ReLU(), nn.Dropout(dropout), nn.Linear(512, 256))
        layer = nn.TransformerEncoderLayer(d_model=256, nhead=8, dim_feedforward=512, dropout=dropout, batch_first=True)
        self.esm_encoder = nn.TransformerEncoder(layer, num_layers=2, enable_nested_tensor=False)
        # 浓度分支降维：1 -> 64 -> 64（原为 128），微调集浓度域偏移大、组内信号弱，降低其表达容量
        self.sm_proj = nn.Sequential(nn.Linear(1, 64), nn.ReLU(), nn.Linear(64, 64), nn.LayerNorm(64))
        self.enz_proj = nn.Sequential(nn.Linear(1, 64), nn.ReLU(), nn.Linear(64, 64), nn.LayerNorm(64))
        #256(esm_pooled) + 64(enz) + 256(mol) + 64(sm) = 640
        self.fc1, self.bn1 = nn.Linear(640, hidden_dim), nn.BatchNorm1d(hidden_dim)
        self.fc2, self.bn2 = nn.Linear(hidden_dim, hidden_dim), nn.BatchNorm1d(hidden_dim)
        self.fc3, self.bn3 = nn.Linear(hidden_dim, hidden_dim // 2), nn.BatchNorm1d(hidden_dim // 2)
        self.fc4, self.dropout = nn.Linear(hidden_dim // 2, 1), nn.Dropout(0.2)

    def forward(self, esm, mask, mol, sm, enz):
        x = self.esm_proj(esm)
        x = self.esm_encoder(x, src_key_padding_mask=~mask)
        m = mask.unsqueeze(-1).float()
        pooled = (x * m).sum(1) / m.sum(1).clamp_min(1e-8)
        x = torch.cat([pooled, self.enz_proj(enz), self.mol_proj(mol), self.sm_proj(sm)], dim=-1)
        x = F.relu(self.bn1(self.fc1(x)))
        residual = x
        x = self.dropout(F.relu(self.bn2(self.fc2(x)))) + residual
        x = F.relu(self.bn3(self.fc3(x)))
        return self.fc4(x).squeeze(-1)


# ============================================================
# Evaluation
# ============================================================

@torch.no_grad()
def evaluate(model, loader, device, loss_fn=None):
    model.eval()
    pred_log_all, true_log_all = [], []
    total_loss, n_batches = 0.0, 0

    for esm, mask, mol, sm, enz, y_log in loader:
        esm, mask = esm.to(device), mask.to(device)
        mol, sm, enz = mol.to(device), sm.to(device), enz.to(device)
        y_log = y_log.to(device)

        pred_log = model(esm, mask, mol, sm, enz)
        if loss_fn is not None:
            total_loss += loss_fn(pred_log, y_log).item()
            n_batches += 1

        pred_log_all.extend(pred_log.detach().cpu().numpy().tolist())
        true_log_all.extend(y_log.detach().cpu().numpy().tolist())

    pred_log = np.asarray(pred_log_all, dtype=float)
    true_log = np.asarray(true_log_all, dtype=float)

    # Report metrics on the original Activity scale.
    y_true = np.expm1(true_log).clip(min=0.0)
    y_pred = np.expm1(pred_log).clip(min=0.0)

    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred) if len(y_true) > 1 else float("nan")
    pearson = safe_corr(y_true, y_pred, "pearson")
    spearman = safe_corr(y_true, y_pred, "spearman")
    log_mae = mean_absolute_error(true_log, pred_log)
    log_rmse = np.sqrt(mean_squared_error(true_log, pred_log))

    # Activity == 0 exactly when y_true == 0, so the mask is built directly
    # from the target without extra bookkeeping.
    zero_mask = y_true <= 0.0
    nonzero_mask = ~zero_mask
    zero_mae = (
        float(np.mean(np.abs(y_true[zero_mask] - y_pred[zero_mask])))
        if zero_mask.any() else float("nan")
    )
    nonzero_mae = (
        float(np.mean(np.abs(y_true[nonzero_mask] - y_pred[nonzero_mask])))
        if nonzero_mask.any() else float("nan")
    )

    return {
        "loss": total_loss / max(n_batches, 1),
        "rmse": float(rmse),
        "mae": float(mae),
        "r2": float(r2),
        "pearson": pearson,
        "spearman": spearman,
        "log_mae": float(log_mae),
        "log_rmse": float(log_rmse),
        "zero_mae": zero_mae,
        "nonzero_mae": nonzero_mae,
        "y_true": y_true,
        "y_pred": y_pred,
    }


def weighted_smooth_l1(pred_log, target_log, beta=SMOOTH_L1_BETA, pos_weight=POS_WEIGHT):
    """Weighted SmoothL1: non-zero targets are up-weighted by pos_weight.

    target_log > 0 exactly when Activity > 0, so the mask is
    built directly from the target without extra bookkeeping.
    """
    err = F.smooth_l1_loss(pred_log, target_log, beta=beta, reduction="none")
    weights = torch.where(
        target_log > 0.0,
        torch.full_like(target_log, pos_weight),
        torch.ones_like(target_log),
    )
    return (err * weights).sum() / weights.sum()


def train_model(model, train_loader, val_loader, device):
    loss_fn = weighted_smooth_l1
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=8, min_lr=1e-6
    )

    best_val = float("inf")
    best_epoch = 0
    bad_epochs = 0
    best_path = os.path.join(OUT_DIR, "best_model.pth")
    history = []

    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_loss_sum, train_batches = 0.0, 0

        for esm, mask, mol, sm, enz, y_log in train_loader:
            esm, mask = esm.to(device), mask.to(device)
            mol, sm, enz = mol.to(device), sm.to(device), enz.to(device)
            y_log = y_log.to(device)

            optimizer.zero_grad(set_to_none=True)
            pred_log = model(esm, mask, mol, sm, enz)
            loss = loss_fn(pred_log, y_log)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            train_loss_sum += loss.item()
            train_batches += 1

        train_loss = train_loss_sum / max(train_batches, 1)
        val_metrics = evaluate(model, val_loader, device, loss_fn)

        # Monitor the weighted validation loss so the early-stopping criterion
        # matches the value that is printed (previously log_mae was used here).
        val_monitor = val_metrics["loss"]
        scheduler.step(val_monitor)

        lr_now = optimizer.param_groups[0]["lr"]
        print(
            f"Epoch {epoch:03d}/{EPOCHS} | "
            f"TrainLoss={train_loss:.5f} | ValLoss={val_metrics['loss']:.5f} | "
            f"Val logMAE={val_metrics['log_mae']:.5f} | "
            f"Val RMSE={val_metrics['rmse']:.5f} | "
            f"Val MAE={val_metrics['mae']:.5f} | "
            f"Val nzMAE={val_metrics['nonzero_mae']:.5f} | "
            f"Val zeroMAE={val_metrics['zero_mae']:.5f} | "
            f"Val R2={val_metrics['r2']:.4f} | "
            f"Pearson={val_metrics['pearson']:.4f} | "
            f"LR={lr_now:.2e}"
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_metrics["loss"],
            "val_log_mae": val_metrics["log_mae"],
            "val_rmse": val_metrics["rmse"],
            "val_mae": val_metrics["mae"],
            "val_zero_mae": val_metrics["zero_mae"],
            "val_nonzero_mae": val_metrics["nonzero_mae"],
            "val_r2": val_metrics["r2"],
            "val_pearson": val_metrics["pearson"],
            "val_spearman": val_metrics["spearman"],
        })

        # Select model by the weighted validation loss, not test performance.
        if val_monitor < best_val - MIN_DELTA:
            best_val = val_monitor
            best_epoch = epoch
            bad_epochs = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch,
                    "val_loss": best_val,
                },
                best_path,
            )
        else:
            bad_epochs += 1
            if bad_epochs >= PATIENCE:
                print(f"Early stopping at epoch {epoch}; best epoch={best_epoch}")
                break

    pd.DataFrame(history).to_csv(
        os.path.join(OUT_DIR, "training_history.csv"), index=False
    )
    print(f"Best model: {best_path} | epoch={best_epoch} | val loss={best_val:.6f}")
    return best_path


# ============================================================
# Main
# ============================================================

def main():
    set_seed(SEED)
    print("Device:", DEVICE)

    # Load precomputed features.
    for p in [CSV_PATH, ESM_PKL, MOL_PKL, TRAIN_TXT, VAL_TXT, TEST_TXT]:
        if not os.path.isfile(p):
            raise FileNotFoundError(f"Required file not found: {p}")

    print("Loading ESM features...")
    with open(ESM_PKL, "rb") as f:
        esm_dict = pickle.load(f)
    print("Loading MolFormer features...")
    with open(MOL_PKL, "rb") as f:
        mol_dict = pickle.load(f)
    print(f"ESM entries={len(esm_dict)} | MolFormer entries={len(mol_dict)}")

    # Read CSV and split by idx. The txt files must contain CSV idx values.
    df = pd.read_csv(CSV_PATH, dtype={ID_COL: str})
    required = [ID_COL, ENZYME_COL, SMILES_COL, LABEL_COL]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise KeyError(f"CSV missing required columns: {missing}; found={list(df.columns)}")

    df[ID_COL] = df[ID_COL].astype(str).str.strip()
    df[ENZYME_COL] = df[ENZYME_COL].astype(str)
    df[SMILES_COL] = df[SMILES_COL].astype(str)
    df[LABEL_COL] = pd.to_numeric(df[LABEL_COL], errors="coerce")
    df = df.dropna(subset=[ID_COL, ENZYME_COL, SMILES_COL, LABEL_COL]).copy()
    df[LABEL_COL] = df[LABEL_COL].clip(lower=0.0)

    train_ids = read_ids(TRAIN_TXT)
    val_ids = read_ids(VAL_TXT)
    test_ids = read_ids(TEST_TXT)

    # Check split leakage at the enzyme level.
    train_df = df[df[ID_COL].isin(train_ids)].copy()
    val_df = df[df[ID_COL].isin(val_ids)].copy()
    test_df = df[df[ID_COL].isin(test_ids)].copy()

    if min(len(train_df), len(val_df), len(test_df)) == 0:
        raise ValueError(
            "At least one split is empty. Check whether txt files contain idx values "
            "matching the CSV idx column."
        )

    name_sets = [
        set(train_df[ENZYME_COL]), set(val_df[ENZYME_COL]), set(test_df[ENZYME_COL])
    ]
    if name_sets[0] & name_sets[1] or name_sets[0] & name_sets[2] or name_sets[1] & name_sets[2]:
        raise ValueError("Name leakage detected: the same enzyme Name occurs in multiple splits.")

    print(
        f"Split sizes: train={len(train_df)}, val={len(val_df)}, test={len(test_df)} | "
        f"enzymes={len(name_sets[0])}/{len(name_sets[1])}/{len(name_sets[2])}"
    )

    # Detect concentration columns.
    sm_col = find_column(
        df, SM_COL,
        ["SM loading (mM)", "SM Loading (mM)", "Substrate loading (mM)",
         "Substrate Loading (mM)", "SM Loading(mM)", "底物浓度(mM)",
         "底物浓度", "SM loading (nM)", "SM Loading (nM)"],
        "substrate concentration"
    )
    enz_col = find_column(
        df, ENZ_COL,
        ["Enzyme Loading(nM)", "Enzyme Loading (nM)", "Enzyme loading (nM)",
         "Enzyme concentration (nM)", "酶浓度(nM)", "酶浓度",
         "Enzyme Loading (mM)", "Enzyme loading (mM)", "Enzyme Loading(mM)"],
        "enzyme concentration"
    )
    print(f"Concentration columns: substrate='{sm_col}' ({SM_UNIT}), enzyme='{enz_col}' ({ENZ_UNIT})")

    # Convert to mol/L. Log10 is suitable for concentration spanning orders of magnitude.
    for d in [train_df, val_df, test_df]:
        d["_SM_M"] = concentration_to_molar(d[sm_col], SM_UNIT)
        d["_ENZ_M"] = concentration_to_molar(d[enz_col], ENZ_UNIT)

    # Zero concentration is invalid for log10; use a tiny positive floor.
    for d in [train_df, val_df, test_df]:
        d["_SM_LOG"] = np.log10(d["_SM_M"].clip(lower=1e-15))
        d["_ENZ_LOG"] = np.log10(d["_ENZ_M"].clip(lower=1e-15))

    sm_mean = float(train_df["_SM_LOG"].mean())
    sm_std = float(train_df["_SM_LOG"].std())
    enz_mean = float(train_df["_ENZ_LOG"].mean())
    enz_std = float(train_df["_ENZ_LOG"].std())

    # If a concentration is constant in training, map it to zero.
    sm_std = sm_std if np.isfinite(sm_std) and sm_std > 1e-8 else 1.0
    enz_std = enz_std if np.isfinite(enz_std) and enz_std > 1e-8 else 1.0

    for d in [train_df, val_df, test_df]:
        d["SM_norm"] = (d["_SM_LOG"] - sm_mean) / sm_std
        d["ENZ_norm"] = (d["_ENZ_LOG"] - enz_mean) / enz_std
        d["y_log"] = np.log1p(d[LABEL_COL].astype(float))

    print(f"SM log10(M) train mean/std: {sm_mean:.6f}/{sm_std:.6f}")
    print(f"ENZ log10(M) train mean/std: {enz_mean:.6f}/{enz_std:.6f}")

    # Print label distribution for every split.
    for name, d in [("Train", train_df), ("Val", val_df), ("Test", test_df)]:
        y = d[LABEL_COL].to_numpy(dtype=float)
        print(
            f"{name}: n={len(y)}, zero={np.sum(y == 0)} ({np.mean(y == 0):.2%}), "
            f"nonzero={np.sum(y > 0)}, mean={np.mean(y):.4f}, "
            f"std={np.std(y):.4f}, max={np.max(y):.4f}"
        )

    # Verify feature dimensions using one sample.
    esm_example, _ = get_esm_item(esm_dict, train_df.iloc[0][ENZYME_COL])
    mol_example = get_mol_item(mol_dict, train_df.iloc[0][SMILES_COL])
    esm_dim = int(esm_example.shape[-1])
    mol_dim = int(mol_example.numel())
    print(f"Detected feature dimensions: ESM={esm_dim}, MolFormer={mol_dim}")

    train_set = ActivityDataset(train_df, esm_dict, mol_dict)
    val_set = ActivityDataset(val_df, esm_dict, mol_dict)
    test_set = ActivityDataset(test_df, esm_dict, mol_dict)

    train_loader = DataLoader(
        train_set, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=NUM_WORKERS, pin_memory=(DEVICE == "cuda"),
        collate_fn=collate_fn, drop_last=False
    )
    val_loader = DataLoader(
        val_set, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=(DEVICE == "cuda"),
        collate_fn=collate_fn
    )
    test_loader = DataLoader(
        test_set, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=(DEVICE == "cuda"),
        collate_fn=collate_fn
    )

    model = ActivityRegressor(
        esm_dim=esm_dim, mol_dim=mol_dim, dropout=DROPOUT
    ).to(DEVICE)

    print(model)
    best_path = train_model(model, train_loader, val_loader, DEVICE)

    # Test is evaluated exactly once after model selection.
    checkpoint = torch.load(best_path, map_location=DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_metrics = evaluate(model, test_loader, DEVICE)

    print("\n========== FINAL TEST ==========")
    for k in ["rmse", "mae", "r2", "pearson", "spearman",
              "log_mae", "log_rmse", "zero_mae", "nonzero_mae"]:
        print(f"{k:>12s}: {test_metrics[k]:.6f}")

    # Save test predictions with original idx / enzyme / substrate / true / predicted.
    pred_df = test_df[[ID_COL, ENZYME_COL, SMILES_COL, LABEL_COL]].reset_index(drop=True).copy()
    pred_df["Activity_pred"] = test_metrics["y_pred"]
    pred_df.to_csv(os.path.join(OUT_DIR, "test_predictions.csv"), index=False)

    with open(os.path.join(OUT_DIR, "concentration_normalization.pkl"), "wb") as f:
        pickle.dump({
            "SM_COL": sm_col, "ENZ_COL": enz_col,
            "SM_UNIT": SM_UNIT, "ENZ_UNIT": ENZ_UNIT,
            "SM_LOG10_M_MEAN": sm_mean, "SM_LOG10_M_STD": sm_std,
            "ENZ_LOG10_M_MEAN": enz_mean, "ENZ_LOG10_M_STD": enz_std
        }, f)

    print(f"\nAll outputs saved to: {OUT_DIR}")


if __name__ == "__main__":
    main()
