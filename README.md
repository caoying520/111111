# -*- coding: utf-8 -*-
"""
Activity Regression Training
Architecture strictly matches the uploaded prediction script:
ESM2 NPY/Memmap + MolFormer PKL + independent SM/ENZ concentration branches.
Target: log1p(Activity); checkpoint key: model_state_dict.
"""

import os
import gc
import json
import pickle
import random
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

# ================= 路径配置 =================
CSV_PATH = "/data/.../13k_std.csv"
ESM_DIR = "/data/.../ESM_memmap"
MOL_PKL_PATH = "/data/.../MolFormer.pkl"

TRAIN_IDX_PATH = "/data/.../train.txt"
VAL_IDX_PATH = "/data/.../val.txt"
TEST_IDX_PATH = "/data/.../test.txt"

OUTPUT_DIR = "/data/.../model_Activity_dual_concentration"

# ================= 数据配置 =================
NAME_COL = "Name"
SUBSTRATE_COL = "SM"
LABEL_COL = "Activity"

SM_COL = "SM Loading(mM)"
ENZ_COL = "Enzyme Loading(mM)"

SM_UNIT = "mM"
ENZ_UNIT = "mM"

# ================= 训练参数 =================
BATCH_SIZE = 32
EPOCHS = 200
LEARNING_RATE = 2e-4
WEIGHT_DECAY = 1e-4
DROPOUT = 0.2
PATIENCE = 20
NUM_WORKERS = 0
SEED = 123

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def read_idx_file(path):
    """支持每行一个整数，也兼容空格、逗号或制表符分隔的idx文件。"""
    values = []
    with open(path, "r", encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            for token in line.replace(",", " ").replace("\t", " ").split():
                try:
                    values.append(int(float(token)))
                except ValueError:
                    continue
    if not values:
        raise ValueError(f"idx文件没有读取到整数：{path}")
    return np.asarray(values, dtype=np.int64)


def resolve_indices(values, df, id_col):
    """优先按CSV的idx列匹配；没有匹配列时将idx解释为0-based行号。"""
    if id_col in df.columns:
        ids = pd.to_numeric(df[id_col], errors="coerce")
        if ids.notna().all():
            id_to_pos = {int(v): i for i, v in enumerate(ids.to_numpy())}
            if all(int(v) in id_to_pos for v in values):
                return np.asarray([id_to_pos[int(v)] for v in values], dtype=np.int64)
    if values.min() >= 0 and values.max() < len(df):
        return values.astype(np.int64)
    raise ValueError(
        f"idx无法映射到CSV行：范围[{values.min()}, {values.max()}]，"
        f"CSV行数={len(df)}。请检查idx文件与CSV是否对应，或确认 --id_col。"
    )


UNIT_TO_M = {"M": 1.0, "mM": 1e-3, "uM": 1e-6, "μM": 1e-6, "µM": 1e-6, "nM": 1e-9, "pM": 1e-12}


def concentration_log10_m(values, unit, col_name):
    unit = str(unit).strip()
    if unit not in UNIT_TO_M:
        raise ValueError(f"{col_name}不支持单位 {unit}，支持：{list(UNIT_TO_M)}")
    values = pd.to_numeric(pd.Series(values), errors="coerce").to_numpy(dtype=np.float64)
    if not np.isfinite(values).all() or np.any(values <= 0):
        bad = np.where((~np.isfinite(values)) | (values <= 0))[0][:10]
        raise ValueError(f"{col_name}存在非数值、NaN、Inf或<=0的浓度，位置示例：{bad.tolist()}")
    return np.log10(values * UNIT_TO_M[unit]).astype(np.float32)


def load_mol_item(mol_dict, name, mol_dim=768):
    key = str(name).strip()
    if key not in mol_dict:
        raise KeyError(f"MolFormer PKL中找不到底物特征：{key}")
    item = mol_dict[key]
    if isinstance(item, dict):
        for k in ("embedding", "emb", "features", "feature"):
            if k in item:
                item = item[k]
                break
    if isinstance(item, torch.Tensor):
        arr = item.detach().cpu().float().reshape(-1).numpy()
    else:
        arr = np.asarray(item, dtype=np.float32).reshape(-1)
    if arr.size != mol_dim:
        raise ValueError(f"底物 {key} 的MolFormer维度为{arr.size}，预期{mol_dim}")
    return arr.astype(np.float32, copy=False)


class ActivityDataset(Dataset):
    def __init__(self, df, indices, esm_emb, esm_mask, name_to_idx, mol_dict,
                 name_col, substrate_col, label_col, sm_norm, enz_norm):
        self.df = df.iloc[indices].reset_index(drop=True)
        self.original_indices = np.asarray(indices, dtype=np.int64)
        self.esm_emb = esm_emb
        self.esm_mask = esm_mask
        self.name_to_idx = name_to_idx
        self.mol_dict = mol_dict
        self.name_col = name_col
        self.substrate_col = substrate_col
        self.label_col = label_col
        self.sm_norm = sm_norm
        self.enz_norm = enz_norm
        self._mol_cache = {}

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        enz_name = str(row[self.name_col]).strip()
        sm_name = str(row[self.substrate_col]).strip()
        if enz_name not in self.name_to_idx:
            raise KeyError(f"ESM特征中找不到酶：{enz_name}")
        eidx = self.name_to_idx[enz_name]
        emb = torch.from_numpy(np.array(self.esm_emb[eidx], dtype=np.float32, copy=True))
        mask = torch.from_numpy(np.array(self.esm_mask[eidx], dtype=np.bool_, copy=True))
        if sm_name not in self._mol_cache:
            self._mol_cache[sm_name] = load_mol_item(self.mol_dict, sm_name)
        mol = torch.from_numpy(self._mol_cache[sm_name].copy())
        source_i = int(self.original_indices[i])
        sm = torch.tensor([self.sm_norm[source_i]], dtype=torch.float32)
        enz = torch.tensor([self.enz_norm[source_i]], dtype=torch.float32)
        y = torch.tensor(float(row[self.label_col]), dtype=torch.float32)
        return emb, mask, mol, sm, enz, y


class ActivityRegressor(nn.Module):
    """与用户上传的predict脚本保持完全一致。"""
    def __init__(self, esm_dim=1280, mol_dim=768, dropout=0.2):
        super().__init__()
        self.esm_proj = nn.Sequential(
            nn.Linear(esm_dim, 512), nn.LayerNorm(512), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(512, 256), nn.LayerNorm(256), nn.GELU()
        )
        self.mol_proj = nn.Sequential(
            nn.Linear(mol_dim, 512), nn.LayerNorm(512), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(512, 256), nn.LayerNorm(256), nn.GELU()
        )
        self.sm_proj = nn.Sequential(nn.Linear(1, 64), nn.GELU(), nn.Linear(64, 64), nn.GELU())
        self.enz_proj = nn.Sequential(nn.Linear(1, 64), nn.GELU(), nn.Linear(64, 64), nn.GELU())
        self.fusion = nn.Sequential(
            nn.Linear(1152, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(256, 128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(128, 1)
        )

    def forward(self, esm_emb, esm_mask, mol_feat, sm_conc, enz_conc):
        esm_token = self.esm_proj(esm_emb)
        mask = esm_mask.unsqueeze(-1).float()
        esm_pool = (esm_token * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
        mol = self.mol_proj(mol_feat)
        sm = self.sm_proj(sm_conc)
        enz = self.enz_proj(enz_conc)
        interaction_mul = esm_pool * mol
        interaction_abs = torch.abs(esm_pool - mol)
        fused = torch.cat([esm_pool, mol, interaction_mul, interaction_abs, sm, enz], dim=-1)
        return self.fusion(fused).squeeze(-1)


def regression_metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    err = y_pred - y_true
    mse = float(np.mean(err ** 2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(err)))
    denom = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = float(1.0 - np.sum(err ** 2) / denom) if denom > 0 else float("nan")
    if np.std(y_true) > 0 and np.std(y_pred) > 0:
        pearson = float(np.corrcoef(y_true, y_pred)[0, 1])
        try:
            from scipy.stats import spearmanr
            spearman = float(spearmanr(y_true, y_pred).statistic)
        except Exception:
            spearman = float("nan")
    else:
        pearson, spearman = float("nan"), float("nan")
    return {"MSE": mse, "RMSE": rmse, "MAE": mae, "R2": r2,
            "Pearson": pearson, "Spearman": spearman, "Bias": float(np.mean(err))}


def run_epoch(model, loader, criterion, device, optimizer=None, grad_clip=1.0, desc=""):
    is_train = optimizer is not None
    model.train(is_train)
    losses, pred_log_all, y_all = [], [], []
    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for batch in tqdm(loader, desc=desc, leave=False):
            esm, mask, mol, sm, enz, y = batch
            esm = esm.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True)
            mol = mol.to(device, non_blocking=True)
            sm = sm.to(device, non_blocking=True)
            enz = enz.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            # Activity标签非负，训练目标为log1p(Activity)
            target = torch.log1p(y.clamp_min(0.0))
            if is_train:
                optimizer.zero_grad(set_to_none=True)
            pred_log = model(esm, mask, mol, sm, enz)
            loss = criterion(pred_log, target)
            if is_train:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
            losses.append(float(loss.detach().cpu()))
            pred_log_all.append(pred_log.detach().cpu().numpy())
            y_all.append(y.detach().cpu().numpy())

    pred_log = np.concatenate(pred_log_all)
    y_true = np.concatenate(y_all)
    pred_activity = np.maximum(np.expm1(pred_log), 0.0)
    return float(np.mean(losses)), regression_metrics(y_true, pred_activity), float(
        np.mean(np.abs(pred_log - np.log1p(np.maximum(y_true, 0.0))))
    )


def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device(args.device)
    os.makedirs(args.output_dir, exist_ok=True)
    print("Device:", device)

    print("\n[1/7] Loading CSV and split indices...")
    df = pd.read_csv(args.csv)
    required = [args.name_col, args.substrate_col, args.label_col, args.sm_col, args.enz_col]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"CSV缺少列：{missing}；当前列名：{df.columns.tolist()}")
    for c in (args.name_col, args.substrate_col):
        df[c] = df[c].astype(str).str.strip()
    for c in (args.label_col, args.sm_col, args.enz_col):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    if df[required].isna().any().any():
        bad = df[required].isna().sum()
        raise ValueError(f"必要列存在空值或非数值：\n{bad[bad > 0]}")
    if (df[args.label_col] < 0).any():
        raise ValueError("Activity存在负值；当前训练目标log1p(Activity)要求Activity>=0。")

    tr_raw, va_raw, te_raw = [read_idx_file(x) for x in (args.train_idx, args.val_idx, args.test_idx)]
    tr_idx, va_idx, te_idx = [resolve_indices(x, df, args.id_col) for x in (tr_raw, va_raw, te_raw)]
    if len(set(tr_idx) & set(va_idx)) or len(set(tr_idx) & set(te_idx)) or len(set(va_idx) & set(te_idx)):
        raise ValueError("train/val/test索引存在重叠，请检查三个idx文件。")
    print(f"Split samples: train={len(tr_idx)}, val={len(va_idx)}, test={len(te_idx)}")

    print("\n[2/7] Loading ESM2 memmap...")
    esm_dir = args.esm_dir
    esm_emb = np.load(os.path.join(esm_dir, "emb.npy"), mmap_mode="r")
    esm_mask = np.load(os.path.join(esm_dir, "mask.npy"), mmap_mode="r")
    with open(os.path.join(esm_dir, "names.json"), "r", encoding="utf-8") as f:
        esm_names = json.load(f)
    if esm_emb.ndim != 3 or esm_emb.shape[1:] != (400, 1280):
        raise ValueError(f"ESM emb形状应为(N,400,1280)，实际：{esm_emb.shape}")
    if esm_mask.shape != esm_emb.shape[:2] or len(esm_names) != esm_emb.shape[0]:
        raise ValueError("ESM emb、mask、names数量或形状不一致。")
    name_to_idx = {str(n).strip(): i for i, n in enumerate(esm_names)}
    missing_enz = sorted(set(df[args.name_col]) - set(name_to_idx))
    if missing_enz:
        raise ValueError(f"{len(missing_enz)}种酶缺少ESM特征，示例：{missing_enz[:10]}")
    print("ESM shape:", esm_emb.shape)

    print("\n[3/7] Loading MolFormer PKL...")
    with open(args.mol_pkl, "rb") as f:
        mol_dict = pickle.load(f)
    missing_sm = sorted(set(df[args.substrate_col]) - set(mol_dict.keys()))
    if missing_sm:
        raise ValueError(f"{len(missing_sm)}种底物缺少MolFormer特征，示例：{missing_sm[:10]}")
    print("MolFormer entries:", len(mol_dict))

    print("\n[4/7] Concentration preprocessing...")
    sm_log = concentration_log10_m(df[args.sm_col], args.sm_unit, args.sm_col)
    enz_log = concentration_log10_m(df[args.enz_col], args.enz_unit, args.enz_col)
    sm_mean, sm_std = float(sm_log[tr_idx].mean()), float(sm_log[tr_idx].std())
    enz_mean, enz_std = float(enz_log[tr_idx].mean()), float(enz_log[tr_idx].std())
    sm_std = max(sm_std, 1e-6)
    enz_std = max(enz_std, 1e-6)
    sm_norm = ((sm_log - sm_mean) / sm_std).astype(np.float32)
    enz_norm = ((enz_log - enz_mean) / enz_std).astype(np.float32)
    norm_info = {
        "SM_LOG10_M_MEAN": sm_mean, "SM_LOG10_M_STD": sm_std,
        "ENZ_LOG10_M_MEAN": enz_mean, "ENZ_LOG10_M_STD": enz_std,
        "SM_COL": args.sm_col, "ENZ_COL": args.enz_col,
        "SM_UNIT": args.sm_unit, "ENZ_UNIT": args.enz_unit
    }
    norm_path = os.path.join(args.output_dir, "concentration_normalization.pkl")
    with open(norm_path, "wb") as f:
        pickle.dump(norm_info, f)
    print(f"SM log10(M): mean={sm_mean:.6f}, std={sm_std:.6f}")
    print(f"ENZ log10(M): mean={enz_mean:.6f}, std={enz_std:.6f}")

    print("\n[5/7] Building datasets and loaders...")
    common = dict(esm_emb=esm_emb, esm_mask=esm_mask, name_to_idx=name_to_idx,
                  mol_dict=mol_dict, name_col=args.name_col, substrate_col=args.substrate_col,
                  label_col=args.label_col, sm_norm=sm_norm, enz_norm=enz_norm)
    train_ds = ActivityDataset(df, tr_idx, **common)
    val_ds = ActivityDataset(df, va_idx, **common)
    test_ds = ActivityDataset(df, te_idx, **common)
    loader_args = dict(batch_size=args.batch_size, num_workers=args.num_workers,
                       pin_memory=(device.type == "cuda"), persistent_workers=(args.num_workers > 0))
    train_loader = DataLoader(train_ds, shuffle=True, **loader_args)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_args)
    test_loader = DataLoader(test_ds, shuffle=False, **loader_args)

    print("\n[6/7] Training...")
    model = ActivityRegressor(dropout=args.dropout).to(device)
    criterion = nn.L1Loss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=6, min_lr=1e-6
    )
    best_val = float("inf")
    best_epoch = 0
    bad_epochs = 0
    history = []
    best_path = os.path.join(args.output_dir, "best_model.pth")

    for epoch in range(1, args.epochs + 1):
        train_loss, train_metrics, train_log_mae = run_epoch(
            model, train_loader, criterion, device, optimizer, args.grad_clip, f"Train {epoch}"
        )
        val_loss, val_metrics, val_log_mae = run_epoch(
            model, val_loader, criterion, device, None, args.grad_clip, f"Valid {epoch}"
        )
        scheduler.step(val_log_mae)
        lr_now = optimizer.param_groups[0]["lr"]
        print(
            f"Epoch {epoch:03d} | lr={lr_now:.2e} | "
            f"Train loss={train_loss:.5f}, logMAE={train_log_mae:.5f}, "
            f"MAE={train_metrics['MAE']:.5f}, R2={train_metrics['R2']:.4f} | "
            f"Val loss={val_loss:.5f}, logMAE={val_log_mae:.5f}, "
            f"MAE={val_metrics['MAE']:.5f}, R2={val_metrics['R2']:.4f}"
        )
        history.append({
            "epoch": epoch, "lr": lr_now, "train_loss": train_loss, "val_loss": val_loss,
            "train_logMAE": train_log_mae, "val_logMAE": val_log_mae,
            **{f"train_{k}": v for k, v in train_metrics.items()},
            **{f"val_{k}": v for k, v in val_metrics.items()}
        })
        if val_log_mae < best_val - args.min_delta:
            best_val = val_log_mae
            best_epoch = epoch
            bad_epochs = 0
            torch.save({
                "model_state_dict": model.state_dict(),
                "epoch": epoch, "best_val_logMAE": best_val,
                "model_config": {"esm_dim": 1280, "mol_dim": 768, "dropout": args.dropout},
                "target_transform": "log1p",
                "concentration_norm": norm_info
            }, best_path)
            print(f"  -> Saved best model: {best_path}")
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print(f"Early stopping at epoch {epoch}; best epoch={best_epoch}, val logMAE={best_val:.6f}")
                break

    pd.DataFrame(history).to_csv(os.path.join(args.output_dir, "training_history.csv"), index=False)

    print("\n[7/7] Final test evaluation using best checkpoint...")
    checkpoint = torch.load(best_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    test_loss, test_metrics, test_log_mae = run_epoch(
        model, test_loader, criterion, device, None, args.grad_clip, "Test"
    )
    print("\n========== BEST TEST METRICS (Original Activity) ==========")
    for k, v in test_metrics.items():
        print(f"{k}: {v:.6f}")
    print(f"log1p MAE: {test_log_mae:.6f}")
    print(f"Test loss: {test_loss:.6f}")
    print(f"Best epoch: {best_epoch}")
    with open(os.path.join(args.output_dir, "test_metrics.json"), "w", encoding="utf-8") as f:
        json.dump({"test_metrics_original_activity": test_metrics,
                   "test_log1p_MAE": test_log_mae, "test_loss": test_loss,
                   "best_epoch": best_epoch}, f, ensure_ascii=False, indent=2)

    print("\nTraining completed.")
    print("Best model:", best_path)
    print("Normalization:", norm_path)
    print("History:", os.path.join(args.output_dir, "training_history.csv"))
    print("Test metrics:", os.path.join(args.output_dir, "test_metrics.json"))
    del train_loader, val_loader, test_loader, train_ds, val_ds, test_ds
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
