
# -*- coding: utf-8 -*-
"""
Activity regression without concentration branches
- ESM2 + MolFormer pretrained embeddings
- Name-grouped train/val/test splits supplied as idx txt files
- Target: log1p(Activity)
- Keep zero and non-zero samples
- Pure regression: no concentration / classification / ranking branch
- Smaller network + stronger regularization
"""

import os
import random
import pickle
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, r2_score
)
from scipy.stats import pearsonr, spearmanr


# ============================================================
# 1. Paths and configuration
# ============================================================
BASE_DIR = "/data/caoying/softwares/酶R2/enzyme_交接20260609/微调/KRD/13K"

CSV_PATH = os.path.join(BASE_DIR, "13k_std.csv")
ESM_PKL = os.path.join(BASE_DIR, "esm_144KRD.pkl")
MOL_PKL = os.path.join(BASE_DIR, "SM96_std.pkl")

SPLIT_DIR = os.path.join(BASE_DIR, "split_Activity_enz_clean")
TRAIN_TXT = os.path.join(SPLIT_DIR, "train.txt")
VAL_TXT = os.path.join(SPLIT_DIR, "val.txt")
TEST_TXT = os.path.join(SPLIT_DIR, "test.txt")

# 新目录，不覆盖之前带浓度分支的结果
OUT_DIR = os.path.join(BASE_DIR, "model_Activity_no_conc_v1")
os.makedirs(OUT_DIR, exist_ok=True)

SEED = 123
BATCH_SIZE = 64
NUM_WORKERS = 4

EPOCHS = 200
LR = 5e-5
WEIGHT_DECAY = 5e-4
DROPOUT = 0.35

PATIENCE = 15
MIN_DELTA = 1e-5
SMOOTH_L1_BETA = 0.20
GRAD_CLIP = 1.0

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

ID_COL = "idx"
ENZYME_COL = "Name"
SMILES_COL = "SM"
LABEL_COL = "Activity"


# ============================================================
# 2. Reproducibility and helpers
# ============================================================
def set_seed(seed=123):
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def read_ids(path):
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Split file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return set(line.strip() for line in f if line.strip())


def safe_corr(y, pred, method="pearson"):
    y = np.asarray(y, dtype=float)
    pred = np.asarray(pred, dtype=float)

    if len(y) < 2 or np.std(y) < 1e-12 or np.std(pred) < 1e-12:
        return float("nan")

    try:
        if method == "pearson":
            return float(pearsonr(y, pred)[0])
        return float(spearmanr(y, pred)[0])
    except Exception:
        return float("nan")


def get_esm_item(esm_dict, name):
    key = str(name)
    if key not in esm_dict:
        raise KeyError(f"ESM feature missing for Name={key}")

    item = esm_dict[key]

    if isinstance(item, dict):
        emb = item.get(
            "emb", item.get("embedding", item.get("features"))
        )
        mask = item.get("mask", None)
    elif isinstance(item, (tuple, list)) and len(item) >= 2:
        emb, mask = item[0], item[1]
    else:
        emb, mask = item, None

    emb = torch.as_tensor(emb, dtype=torch.float32)

    if emb.ndim != 2:
        raise ValueError(
            f"ESM embedding for {key} must be [L,D], "
            f"got {tuple(emb.shape)}"
        )

    if mask is None:
        mask = torch.ones(emb.shape[0], dtype=torch.bool)
    else:
        mask = torch.as_tensor(mask).reshape(-1).bool()

    L = min(emb.shape[0], mask.shape[0])
    return emb[:L], mask[:L]


def get_mol_item(mol_dict, smiles):
    key = str(smiles)
    if key not in mol_dict:
        raise KeyError(f"MolFormer feature missing for SM={key}")

    item = mol_dict[key]

    if isinstance(item, dict):
        item = item.get(
            "emb", item.get("embedding", item.get("features"))
        )

    feat = torch.as_tensor(item, dtype=torch.float32).reshape(-1)

    if not torch.isfinite(feat).all():
        raise ValueError(f"MolFormer feature contains NaN/Inf: {key}")

    return feat


# ============================================================
# 3. Dataset and collate
# ============================================================
class ActivityDataset(Dataset):
    def __init__(self, df, esm_dict, mol_dict):
        self.df = df.reset_index(drop=True)
        self.esm_dict = esm_dict
        self.mol_dict = mol_dict

        self.names = self.df[ENZYME_COL].astype(str).tolist()
        self.smiles = self.df[SMILES_COL].astype(str).tolist()
        self.y = self.df["y_log"].astype(np.float32).to_numpy()

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        emb, mask = get_esm_item(self.esm_dict, self.names[i])
        mol = get_mol_item(self.mol_dict, self.smiles[i])

        return (
            emb,
            mask,
            mol,
            torch.tensor(self.y[i], dtype=torch.float32)
        )


def collate_fn(batch):
    embs, masks, mols, ys = zip(*batch)

    max_len = max(x.shape[0] for x in embs)
    esm_dim = embs[0].shape[1]

    padded_embs = torch.zeros(
        len(batch), max_len, esm_dim, dtype=torch.float32
    )
    padded_masks = torch.zeros(
        len(batch), max_len, dtype=torch.bool
    )

    for i, (emb, mask) in enumerate(zip(embs, masks)):
        L = min(emb.shape[0], mask.shape[0], max_len)
        padded_embs[i, :L] = emb[:L]
        padded_masks[i, :L] = mask[:L]

    return (
        padded_embs,
        padded_masks,
        torch.stack(mols),
        torch.stack(ys)
    )


# ============================================================
# 4. Smaller regression model: no concentration branch
# ============================================================
class ActivityRegressor(nn.Module):
    def __init__(self, esm_dim, mol_dim, dropout=0.35):
        super().__init__()

        # ESM2: token-wise projection, then masked mean pooling
        self.esm_proj = nn.Sequential(
            nn.Linear(esm_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.GELU()
        )

        # MolFormer projection
        self.mol_proj = nn.Sequential(
            nn.Linear(mol_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.GELU()
        )

        # 128 + 128 + 128 + 128 = 512
        self.fusion = nn.Sequential(
            nn.Linear(512, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1)
        )

    def forward(self, esm_emb, esm_mask, mol_feat):
        esm_token = self.esm_proj(esm_emb)

        mask = esm_mask.unsqueeze(-1).to(esm_token.dtype)
        esm_pool = (esm_token * mask).sum(dim=1)
        esm_pool = esm_pool / mask.sum(dim=1).clamp_min(1.0)

        mol = self.mol_proj(mol_feat)

        interaction_mul = esm_pool * mol
        interaction_abs = torch.abs(esm_pool - mol)

        fused = torch.cat(
            [esm_pool, mol, interaction_mul, interaction_abs],
            dim=-1
        )

        return self.fusion(fused).squeeze(-1)


# ============================================================
# 5. Evaluation: original Activity scale + log scale
# ============================================================
@torch.no_grad()
def evaluate(model, loader, device, criterion=None):
    model.eval()

    pred_log_all = []
    true_log_all = []

    total_loss = 0.0
    total_samples = 0

    for esm, mask, mol, y_log in loader:
        esm = esm.to(device)
        mask = mask.to(device)
        mol = mol.to(device)
        y_log = y_log.to(device)

        pred_log = model(esm, mask, mol)

        if criterion is not None:
            # 按样本数累计，避免最后一个小 batch 权重不一致
            loss = criterion(pred_log, y_log)
            batch_n = y_log.shape[0]
            total_loss += loss.item() * batch_n
            total_samples += batch_n

        pred_log_all.append(pred_log.cpu().numpy())
        true_log_all.append(y_log.cpu().numpy())

    pred_log = np.concatenate(pred_log_all).astype(float)
    true_log = np.concatenate(true_log_all).astype(float)

    # 转回原始 Activity 尺度
    y_true = np.maximum(np.expm1(true_log), 0.0)
    y_pred = np.maximum(np.expm1(pred_log), 0.0)

    # Overall metrics
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred) if len(y_true) > 1 else np.nan

    pearson = safe_corr(y_true, y_pred, "pearson")
    spearman = safe_corr(y_true, y_pred, "spearman")

    # log1p scale metrics
    log_mse = mean_squared_error(true_log, pred_log)
    log_rmse = np.sqrt(log_mse)
    log_mae = mean_absolute_error(true_log, pred_log)
    log_r2 = (
        r2_score(true_log, pred_log)
        if len(true_log) > 1 else np.nan
    )

    # Zero / non-zero metrics
    zero_mask = y_true <= 1e-12
    nonzero_mask = ~zero_mask

    zero_n = int(zero_mask.sum())
    nonzero_n = int(nonzero_mask.sum())

    zero_mae = (
        float(np.mean(np.abs(y_pred[zero_mask])))
        if zero_n else np.nan
    )

    nonzero_mae = (
        float(mean_absolute_error(
            y_true[nonzero_mask], y_pred[nonzero_mask]
        ))
        if nonzero_n else np.nan
    )

    nonzero_rmse = (
        float(np.sqrt(mean_squared_error(
            y_true[nonzero_mask], y_pred[nonzero_mask]
        )))
        if nonzero_n else np.nan
    )

    nonzero_r2 = (
        float(r2_score(
            y_true[nonzero_mask], y_pred[nonzero_mask]
        ))
        if nonzero_n > 1 and np.std(y_true[nonzero_mask]) > 1e-12
        else np.nan
    )

    nonzero_pearson = (
        safe_corr(y_true[nonzero_mask], y_pred[nonzero_mask], "pearson")
        if nonzero_n else np.nan
    )

    nonzero_spearman = (
        safe_corr(y_true[nonzero_mask], y_pred[nonzero_mask], "spearman")
        if nonzero_n else np.nan
    )

    # Prediction bias: positive means over-prediction
    bias = float(np.mean(y_pred - y_true))

    return {
        "loss": total_loss / max(total_samples, 1),
        "n": len(y_true),
        "zero_n": zero_n,
        "zero_fraction": zero_n / max(len(y_true), 1),
        "nonzero_n": nonzero_n,

        "mse": mse,
        "rmse": rmse,
        "mae": mae,
        "r2": r2,
        "pearson": pearson,
        "spearman": spearman,
        "bias": bias,

        "log_mse": log_mse,
        "log_rmse": log_rmse,
        "log_mae": log_mae,
        "log_r2": log_r2,

        "zero_mae": zero_mae,
        "nonzero_mae": nonzero_mae,
        "nonzero_rmse": nonzero_rmse,
        "nonzero_r2": nonzero_r2,
        "nonzero_pearson": nonzero_pearson,
        "nonzero_spearman": nonzero_spearman,

        "y_true": y_true,
        "y_pred": y_pred,
        "pred_log": pred_log,
        "true_log": true_log
    }


def print_metrics(title, m):
    print(f"\n========== {title} ==========")
    print(f"Samples          : {m['n']}")
    print(f"Zero samples     : {m['zero_n']} ({m['zero_fraction']:.2%})")
    print(f"Non-zero samples : {m['nonzero_n']}")

    print("\n[All samples | original Activity]")
    for k in [
        "mse", "rmse", "mae", "r2",
        "pearson", "spearman", "bias"
    ]:
        print(f"{k:>18s}: {m[k]:.6f}")

    print("\n[All samples | log1p(Activity)]")
    for k in ["log_mse", "log_rmse", "log_mae", "log_r2"]:
        print(f"{k:>18s}: {m[k]:.6f}")

    print("\n[Zero samples]")
    print(f"{'zero_mae':>18s}: {m['zero_mae']:.6f}")

    print("\n[Non-zero samples]")
    for k in [
        "nonzero_mae", "nonzero_rmse", "nonzero_r2",
        "nonzero_pearson", "nonzero_spearman"
    ]:
        print(f"{k:>18s}: {m[k]:.6f}")


# ============================================================
# 6. Training
# ============================================================
def train_model(model, train_loader, val_loader, device):
    criterion = nn.SmoothL1Loss(beta=SMOOTH_L1_BETA)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=WEIGHT_DECAY
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=5,
        min_lr=1e-6
    )

    best_val = float("inf")
    best_epoch = 0
    bad_epochs = 0

    best_path = os.path.join(OUT_DIR, "best_model.pth")
    history = []

    for epoch in range(1, EPOCHS + 1):
        model.train()

        train_loss_sum = 0.0
        train_samples = 0

        for esm, mask, mol, y_log in train_loader:
            esm = esm.to(device)
            mask = mask.to(device)
            mol = mol.to(device)
            y_log = y_log.to(device)

            optimizer.zero_grad(set_to_none=True)

            pred_log = model(esm, mask, mol)
            loss = criterion(pred_log, y_log)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), max_norm=GRAD_CLIP
            )
            optimizer.step()

            batch_n = y_log.shape[0]
            train_loss_sum += loss.item() * batch_n
            train_samples += batch_n

        train_loss = train_loss_sum / max(train_samples, 1)

        # Validation metrics
        val_metrics = evaluate(
            model, val_loader, device, criterion
        )

        # Use validation log-MAE for checkpoint selection
        val_monitor = val_metrics["log_mae"]
        scheduler.step(val_monitor)

        lr_now = optimizer.param_groups[0]["lr"]

        print(
            f"Epoch {epoch:03d}/{EPOCHS} | "
            f"TrainLoss={train_loss:.5f} | "
            f"ValLoss={val_metrics['loss']:.5f} | "
            f"Val logMAE={val_metrics['log_mae']:.5f} | "
            f"Val MAE={val_metrics['mae']:.5f} | "
            f"Val RMSE={val_metrics['rmse']:.5f} | "
            f"Val R2={val_metrics['r2']:.4f} | "
            f"Pearson={val_metrics['pearson']:.4f} | "
            f"Spearman={val_metrics['spearman']:.4f} | "
            f"LR={lr_now:.2e}"
        )

        history.append({
            "epoch": epoch,
            "lr": lr_now,
            "train_loss": train_loss,
            "val_loss": val_metrics["loss"],
            "val_log_mae": val_metrics["log_mae"],
            "val_log_rmse": val_metrics["log_rmse"],
            "val_mae": val_metrics["mae"],
            "val_rmse": val_metrics["rmse"],
            "val_r2": val_metrics["r2"],
            "val_pearson": val_metrics["pearson"],
            "val_spearman": val_metrics["spearman"],
            "val_zero_mae": val_metrics["zero_mae"],
            "val_nonzero_mae": val_metrics["nonzero_mae"],
            "val_nonzero_rmse": val_metrics["nonzero_rmse"],
            "val_nonzero_r2": val_metrics["nonzero_r2"]
        })

        # Save best checkpoint according to validation log-MAE
        if val_monitor < best_val - MIN_DELTA:
            best_val = val_monitor
            best_epoch = epoch
            bad_epochs = 0

            torch.save({
                "model_state_dict": model.state_dict(),
                "epoch": epoch,
                "best_val_log_mae": best_val,
                "esm_dim": model.esm_proj[0].in_features,
                "mol_dim": model.mol_proj[0].in_features,
                "config": {
                    "lr": LR,
                    "weight_decay": WEIGHT_DECAY,
                    "dropout": DROPOUT,
                    "batch_size": BATCH_SIZE,
                    "smooth_l1_beta": SMOOTH_L1_BETA
                }
            }, best_path)
        else:
            bad_epochs += 1

        if bad_epochs >= PATIENCE:
            print(
                f"Early stopping at epoch {epoch}; "
                f"best epoch={best_epoch}"
            )
            break

    pd.DataFrame(history).to_csv(
        os.path.join(OUT_DIR, "training_history.csv"),
        index=False
    )

    print(
        f"\nBest model: {best_path} | "
        f"best epoch={best_epoch} | "
        f"best val logMAE={best_val:.6f}"
    )

    return best_path


# ============================================================
# 7. Save predictions
# ============================================================
def save_predictions(df, metrics, filename):
    out = df[
        [ID_COL, ENZYME_COL, SMILES_COL, LABEL_COL]
    ].reset_index(drop=True).copy()

    out["Activity_pred"] = metrics["y_pred"]
    out["Activity_true_log1p"] = metrics["true_log"]
    out["Activity_pred_log1p"] = metrics["pred_log"]
    out["Absolute_error"] = np.abs(
        out[LABEL_COL].to_numpy(dtype=float)
        - out["Activity_pred"].to_numpy(dtype=float)
    )

    out.to_csv(
        os.path.join(OUT_DIR, filename),
        index=False
    )


# ============================================================
# 8. Main
# ============================================================
def main():
    set_seed(SEED)
    print("Device:", DEVICE)

    # Check required files
    required_files = [
        CSV_PATH, ESM_PKL, MOL_PKL,
        TRAIN_TXT, VAL_TXT, TEST_TXT
    ]

    for p in required_files:
        if not os.path.isfile(p):
            raise FileNotFoundError(f"Required file not found: {p}")

    # Load pretrained embeddings
    print("\nLoading ESM features...")
    with open(ESM_PKL, "rb") as f:
        esm_dict = pickle.load(f)

    print("Loading MolFormer features...")
    with open(MOL_PKL, "rb") as f:
        mol_dict = pickle.load(f)

    print(
        f"ESM entries={len(esm_dict)} | "
        f"MolFormer entries={len(mol_dict)}"
    )

    # Read CSV
    df = pd.read_csv(CSV_PATH, dtype={ID_COL: str})

    required_cols = [
        ID_COL, ENZYME_COL, SMILES_COL, LABEL_COL
    ]
    missing = [c for c in required_cols if c not in df.columns]

    if missing:
        raise KeyError(
            f"CSV missing columns: {missing}; "
            f"available columns={list(df.columns)}"
        )

    df[ID_COL] = df[ID_COL].astype(str).str.strip()
    df[ENZYME_COL] = df[ENZYME_COL].astype(str).str.strip()
    df[SMILES_COL] = df[SMILES_COL].astype(str).str.strip()
    df[LABEL_COL] = pd.to_numeric(
        df[LABEL_COL], errors="coerce"
    )

    df = df.dropna(
        subset=[ID_COL, ENZYME_COL, SMILES_COL, LABEL_COL]
    ).copy()

    # Current dataset is expected to have non-negative Activity
    if (df[LABEL_COL] < 0).any():
        raise ValueError(
            "Negative Activity values found. "
            "Please check the label preprocessing before using log1p."
        )

    # Read existing split IDs
    train_ids = read_ids(TRAIN_TXT)
    val_ids = read_ids(VAL_TXT)
    test_ids = read_ids(TEST_TXT)

    if train_ids & val_ids or train_ids & test_ids or val_ids & test_ids:
        raise ValueError("The idx IDs overlap between split txt files.")

    train_df = df[df[ID_COL].isin(train_ids)].copy()
    val_df = df[df[ID_COL].isin(val_ids)].copy()
    test_df = df[df[ID_COL].isin(test_ids)].copy()

    if min(len(train_df), len(val_df), len(test_df)) == 0:
        raise ValueError(
            "At least one split is empty. "
            "Check idx values in the split txt files."
        )

    # Verify enzyme-level separation
    train_names = set(train_df[ENZYME_COL])
    val_names = set(val_df[ENZYME_COL])
    test_names = set(test_df[ENZYME_COL])

    if (
        train_names & val_names
        or train_names & test_names
        or val_names & test_names
    ):
        raise ValueError(
            "Name leakage detected: the same enzyme occurs "
            "in multiple splits."
        )

    print(
        f"\nSplit sizes: "
        f"train={len(train_df)}, "
        f"val={len(val_df)}, "
        f"test={len(test_df)}"
    )
    print(
        f"Enzyme counts: "
        f"train={len(train_names)}, "
        f"val={len(val_names)}, "
        f"test={len(test_names)}"
    )

    # log1p target; retain zeros and non-zeros
    for d in [train_df, val_df, test_df]:
        d["y_log"] = np.log1p(
            d[LABEL_COL].astype(float)
        )

    # Label distribution
    print("\n========== LABEL DISTRIBUTION ==========")
    for name, d in [
        ("Train", train_df),
        ("Val", val_df),
        ("Test", test_df)
    ]:
        y = d[LABEL_COL].to_numpy(dtype=float)
        print(
            f"{name}: n={len(y)}, "
            f"zero={np.sum(y == 0)} ({np.mean(y == 0):.2%}), "
            f"nonzero={np.sum(y > 0)}, "
            f"mean={np.mean(y):.4f}, "
            f"std={np.std(y):.4f}, "
            f"median={np.median(y):.4f}, "
            f"max={np.max(y):.4f}"
        )

    # Detect feature dimensions
    esm_example, _ = get_esm_item(
        esm_dict, train_df.iloc[0][ENZYME_COL]
    )
    mol_example = get_mol_item(
        mol_dict, train_df.iloc[0][SMILES_COL]
    )

    esm_dim = int(esm_example.shape[-1])
    mol_dim = int(mol_example.numel())

    print(
        f"\nDetected feature dimensions: "
        f"ESM={esm_dim}, MolFormer={mol_dim}"
    )

    # Datasets
    train_set = ActivityDataset(
        train_df, esm_dict, mol_dict
    )
    val_set = ActivityDataset(
        val_df, esm_dict, mol_dict
    )
    test_set = ActivityDataset(
        test_df, esm_dict, mol_dict
    )

    # DataLoaders
    loader_kwargs = {
        "batch_size": BATCH_SIZE,
        "num_workers": NUM_WORKERS,
        "pin_memory": DEVICE == "cuda",
        "collate_fn": collate_fn
    }

    train_loader = DataLoader(
        train_set,
        shuffle=True,
        drop_last=False,
        **loader_kwargs
    )

    val_loader = DataLoader(
        val_set,
        shuffle=False,
        **loader_kwargs
    )

    test_loader = DataLoader(
        test_set,
        shuffle=False,
        **loader_kwargs
    )

    # Model
    model = ActivityRegressor(
        esm_dim=esm_dim,
        mol_dim=mol_dim,
        dropout=DROPOUT
    ).to(DEVICE)

    print("\nModel:")
    print(model)

    total_params = sum(
        p.numel() for p in model.parameters()
        if p.requires_grad
    )
    print(f"Trainable parameters: {total_params:,}")

    # Train
    best_path = train_model(
        model, train_loader, val_loader, DEVICE
    )

    # Load best checkpoint
    try:
        checkpoint = torch.load(
            best_path, map_location=DEVICE, weights_only=False
        )
    except TypeError:
        checkpoint = torch.load(
            best_path, map_location=DEVICE
        )

    model.load_state_dict(checkpoint["model_state_dict"])
    print(f"\nLoaded best checkpoint from epoch {checkpoint['epoch']}")

    # Final evaluation using the best checkpoint
    criterion = nn.SmoothL1Loss(beta=SMOOTH_L1_BETA)

    train_metrics = evaluate(
        model, train_loader, DEVICE, criterion
    )
    val_metrics = evaluate(
        model, val_loader, DEVICE, criterion
    )
    test_metrics = evaluate(
        model, test_loader, DEVICE, criterion
    )

    print_metrics("FINAL TRAIN", train_metrics)
    print_metrics("FINAL VALIDATION", val_metrics)
    print_metrics("FINAL TEST", test_metrics)

    # Save predictions
    save_predictions(
        train_df, train_metrics, "train_predictions.csv"
    )
    save_predictions(
        val_df, val_metrics, "val_predictions.csv"
    )
    save_predictions(
        test_df, test_metrics, "test_predictions.csv"
    )

    # Save a compact summary table
    summary_rows = []

    for split_name, m in [
        ("Train", train_metrics),
        ("Val", val_metrics),
        ("Test", test_metrics)
    ]:
        row = {
            "split": split_name,
            "n": m["n"],
            "zero_n": m["zero_n"],
            "zero_fraction": m["zero_fraction"]
        }

        for k in [
            "loss", "mse", "rmse", "mae", "r2",
            "pearson", "spearman", "bias",
            "log_mse", "log_rmse", "log_mae", "log_r2",
            "zero_mae", "nonzero_mae", "nonzero_rmse",
            "nonzero_r2", "nonzero_pearson",
            "nonzero_spearman"
        ]:
            row[k] = m[k]

        summary_rows.append(row)

    pd.DataFrame(summary_rows).to_csv(
        os.path.join(OUT_DIR, "final_metrics.csv"),
        index=False
    )

    print(f"\nAll outputs saved to: {OUT_DIR}")


if __name__ == "__main__":
    main()
