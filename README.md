
# -*- coding: utf-8 -*-
import os
import re
import json
import pickle
import random
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader


# ============================================================
# 1. 路径与参数配置：只需要修改这里
# ============================================================

CSV_PATH = "/data/caoying/softwares/酶R2/enzyme_交接20260609/微调/KRD/13K/13k_std.csv"
ESM_PKL_PATH = "/data/caoying/softwares/酶R2/enzyme_交接20260609/微调/KRD/13K/ESM_144KRD2.pkl"
SM_PKL_PATH = "/data/caoying/softwares/酶R2/enzyme_交接20260609/微调/KRD/13K/SM96_std.pkl"

SPLIT_DIR = "/data/caoying/softwares/酶R2/enzyme_交接20260609/微调/KRD/13K/split_Activity_enz"
TRAIN_IDX_PATH = os.path.join(SPLIT_DIR, "train.txt")
VAL_IDX_PATH = os.path.join(SPLIT_DIR, "val.txt")
TEST_IDX_PATH = os.path.join(SPLIT_DIR, "test.txt")

OUTPUT_DIR = "/data/caoying/softwares/酶R2/enzyme_交接20260609/微调/KRD/13K/重新训练/model_16_64"

NAME_COL = "Name"
SUBSTRATE_COL = "SM"
LABEL_COL = "Activity"
SM_COL = "SM Loading(mM)"
ENZ_COL = "Enzyme Loading(mM)"
IDX_COL = "idx"

# CSV 中浓度列的真实单位
SM_UNIT = "mM"
ENZ_UNIT = "mM"

SEED = 123
BATCH_SIZE = 32
EPOCHS = 200
LEARNING_RATE = 2e-4
WEIGHT_DECAY = 1e-4
DROPOUT = 0.2
PATIENCE = 20
MIN_DELTA = 1e-5
GRAD_CLIP = 1.0
NUM_WORKERS = 0

ESM_DIM = 1280
ESM_MAX_LEN = 400

# 两个浓度分支的隐藏维度
CONC_HIDDEN_DIM = 64

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================
# 2. 随机种子
# ============================================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ============================================================
# 3. PKL 特征读取
# ============================================================

def load_pkl(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"找不到 PKL 文件：{path}")

    print(f"正在读取：{path}")
    with open(path, "rb") as f:
        data = pickle.load(f)

    if not isinstance(data, dict):
        raise TypeError(f"PKL 应该是字典结构，实际类型：{type(data)}")

    print(f"读取完成，特征条目数：{len(data)}")
    return data


def normalize_key(key):
    return str(key).strip()


def get_esm_feature(esm_dict, name):
    key = normalize_key(name)

    if key not in esm_dict:
        raise KeyError(f"ESM PKL 中找不到酶：{key}")

    item = esm_dict[key]

    if not isinstance(item, dict):
        raise TypeError(f"ESM 特征格式错误：{key}")

    if "emb" not in item or "mask" not in item:
        raise KeyError(f"ESM 特征缺少 emb 或 mask：{key}")

    emb = np.asarray(item["emb"], dtype=np.float32)
    mask = np.asarray(item["mask"], dtype=np.float32)

    if emb.ndim != 2:
        raise ValueError(f"{key} 的 ESM emb 应该是二维，实际：{emb.shape}")

    if emb.shape[1] != ESM_DIM:
        raise ValueError(
            f"{key} 的 ESM 特征维度为 {emb.shape[1]}，"
            f"但配置 ESM_DIM={ESM_DIM}"
        )

    if emb.shape[0] != ESM_MAX_LEN:
        raise ValueError(
            f"{key} 的 ESM 长度为 {emb.shape[0]}，"
            f"但配置 ESM_MAX_LEN={ESM_MAX_LEN}"
        )

    if mask.shape != (ESM_MAX_LEN,):
        raise ValueError(f"{key} 的 mask 形状错误：{mask.shape}")

    return emb, mask


def extract_sm_vector(item, key):
    """
    兼容 SM PKL 中常见的几种存储方式：
    1. value 直接是 numpy 数组
    2. value 是 torch.Tensor
    3. value 是包含 embedding/features 的字典
    """

    if isinstance(item, dict):
        candidate_keys = [
            "emb", "embedding", "features", "feature",
            "molformer", "molformer_features"
        ]

        found = False
        for k in candidate_keys:
            if k in item:
                item = item[k]
                found = True
                break

        if not found:
            raise KeyError(
                f"SM PKL 中 {key} 对应的字典没有找到特征字段。"
                f"当前字段：{list(item.keys())}"
            )

    if isinstance(item, torch.Tensor):
        item = item.detach().cpu().numpy()

    arr = np.asarray(item, dtype=np.float32).squeeze()

    if arr.ndim != 1:
        raise ValueError(
            f"SM {key} 的特征应该是一维向量，实际形状：{arr.shape}。"
            "如果保存的是逐 token 特征，需要先明确池化方式。"
        )

    if not np.all(np.isfinite(arr)):
        raise ValueError(f"SM {key} 特征中存在 NaN 或 Inf")

    return arr


def load_all_features(df):
    esm_dict = load_pkl(ESM_PKL_PATH)
    sm_dict = load_pkl(SM_PKL_PATH)

    # 自动推断底物特征维度
    first_sm_key = next(iter(sm_dict))
    first_sm_vector = extract_sm_vector(
        sm_dict[first_sm_key], first_sm_key
    )
    sm_dim = len(first_sm_vector)

    print(f"\nESM 特征维度：{ESM_DIM}")
    print(f"SM 特征维度：{sm_dim}")

    # 检查 CSV 中所有特征是否都存在
    missing_esm = []
    missing_sm = []

    for name in df[NAME_COL].astype(str).str.strip().unique():
        if name not in esm_dict:
            missing_esm.append(name)

    for sm in df[SUBSTRATE_COL].astype(str).str.strip().unique():
        if sm not in sm_dict:
            missing_sm.append(sm)

    if missing_esm:
        raise KeyError(
            f"有 {len(missing_esm)} 个酶没有 ESM 特征，"
            f"示例：{missing_esm[:10]}"
        )

    if missing_sm:
        raise KeyError(
            f"有 {len(missing_sm)} 个底物没有 SM 特征，"
            f"示例：{missing_sm[:10]}"
        )

    print("ESM / SM 特征覆盖检查通过。")
    return esm_dict, sm_dict, sm_dim


# ============================================================
# 4. 读取已有数据划分
# ============================================================

def read_idx_file(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"找不到划分文件：{path}")

    values = []

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()

            if not line or line.startswith("#"):
                continue

            for value in re.split(r"[\s,;]+", line):
                if not value:
                    continue

                try:
                    values.append(int(value))
                except ValueError:
                    # 允许第一行是 idx 等表头
                    continue

    if not values:
        raise ValueError(f"划分文件没有读取到有效索引：{path}")

    return values


def resolve_indices(values, df, split_name):
    """
    优先将 txt 中的值匹配 CSV 的 idx 列。
    如果无法匹配，则按 0-based 行号处理。
    """

    values = np.asarray(values, dtype=np.int64)

    if IDX_COL in df.columns:
        idx_series = pd.to_numeric(df[IDX_COL], errors="coerce")

        if idx_series.notna().all() and idx_series.is_unique:
            idx_to_row = {
                int(value): row
                for row, value in enumerate(idx_series.to_numpy())
            }

            if all(int(v) in idx_to_row for v in values):
                result = np.asarray(
                    [idx_to_row[int(v)] for v in values],
                    dtype=np.int64
                )
            else:
                result = values
        else:
            result = values
    else:
        result = values

    if np.any(result < 0) or np.any(result >= len(df)):
        raise IndexError(
            f"{split_name} 索引超出 CSV 行范围，"
            f"CSV 行数={len(df)}，索引范围={result.min()}~{result.max()}"
        )

    if len(np.unique(result)) != len(result):
        raise ValueError(f"{split_name} 中存在重复索引")

    return result


def load_splits(df):
    train_values = read_idx_file(TRAIN_IDX_PATH)
    val_values = read_idx_file(VAL_IDX_PATH)
    test_values = read_idx_file(TEST_IDX_PATH)

    train_idx = resolve_indices(train_values, df, "train")
    val_idx = resolve_indices(val_values, df, "val")
    test_idx = resolve_indices(test_values, df, "test")

    train_set = set(train_idx.tolist())
    val_set = set(val_idx.tolist())
    test_set = set(test_idx.tolist())

    if train_set & val_set:
        raise ValueError("Train 和 Val 存在重复样本")

    if train_set & test_set:
        raise ValueError("Train 和 Test 存在重复样本")

    if val_set & test_set:
        raise ValueError("Val 和 Test 存在重复样本")

    print("\n数据划分：")
    print(f"Train：{len(train_idx)}")
    print(f"Val：  {len(val_idx)}")
    print(f"Test： {len(test_idx)}")

    return train_idx, val_idx, test_idx


# ============================================================
# 5. 浓度处理
# ============================================================

def concentration_to_molar(values, unit):
    unit = unit.lower().strip()

    factors = {
        "m": 1.0,
        "mm": 1e-3,
        "um": 1e-6,
        "μm": 1e-6,
        "nm": 1e-9
    }

    if unit not in factors:
        raise ValueError(f"不支持的浓度单位：{unit}")

    values = np.asarray(values, dtype=np.float64)

    if not np.all(np.isfinite(values)):
        raise ValueError("浓度列中存在 NaN 或 Inf")

    if np.any(values <= 0):
        raise ValueError(
            "浓度列中存在小于等于 0 的值，无法进行 log10 处理。"
            "请检查浓度数据。"
        )

    return values * factors[unit]


def prepare_concentrations(df, train_idx):
    sm_raw = pd.to_numeric(
        df[SM_COL], errors="coerce"
    ).to_numpy(dtype=np.float64)

    enz_raw = pd.to_numeric(
        df[ENZ_COL], errors="coerce"
    ).to_numpy(dtype=np.float64)

    if not np.all(np.isfinite(sm_raw)):
        raise ValueError(f"{SM_COL} 中存在非数值或缺失值")

    if not np.all(np.isfinite(enz_raw)):
        raise ValueError(f"{ENZ_COL} 中存在非数值或缺失值")

    sm_molar = concentration_to_molar(sm_raw, SM_UNIT)
    enz_molar = concentration_to_molar(enz_raw, ENZ_UNIT)

    # log10(M)
    sm_log = np.log10(sm_molar)
    enz_log = np.log10(enz_molar)

    # 只用训练集计算均值和标准差，避免数据泄漏
    sm_mean = sm_log[train_idx].mean()
    sm_std = sm_log[train_idx].std()

    enz_mean = enz_log[train_idx].mean()
    enz_std = enz_log[train_idx].std()

    sm_std = max(float(sm_std), 1e-8)
    enz_std = max(float(enz_std), 1e-8)

    sm_norm = ((sm_log - sm_mean) / sm_std).astype(np.float32)
    enz_norm = ((enz_log - enz_mean) / enz_std).astype(np.float32)

    concentration_stats = {
        "SM_UNIT": SM_UNIT,
        "ENZ_UNIT": ENZ_UNIT,
        "SM_LOG_MEAN": float(sm_mean),
        "SM_LOG_STD": float(sm_std),
        "ENZ_LOG_MEAN": float(enz_mean),
        "ENZ_LOG_STD": float(enz_std)
    }

    print("\n浓度标准化参数：")
    print(json.dumps(concentration_stats, indent=4, ensure_ascii=False))

    return sm_norm, enz_norm, concentration_stats


# ============================================================
# 6. Dataset
# ============================================================

class ActivityDataset(Dataset):
    def __init__(
        self,
        df,
        indices,
        esm_dict,
        sm_dict,
        sm_norm,
        enz_norm
    ):
        self.df = df
        self.indices = np.asarray(indices, dtype=np.int64)
        self.esm_dict = esm_dict
        self.sm_dict = sm_dict
        self.sm_norm = sm_norm
        self.enz_norm = enz_norm

        self.labels = pd.to_numeric(
            df[LABEL_COL], errors="coerce"
        ).to_numpy(dtype=np.float32)

        if not np.all(np.isfinite(self.labels)):
            raise ValueError("Activity 标签中存在 NaN 或 Inf")

        if np.any(self.labels < 0):
            raise ValueError(
                "当前代码使用 log1p(Activity)，"
                "因此 Activity 不能有负数。"
            )

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        source_i = int(self.indices[i])
        row = self.df.iloc[source_i]

        name = normalize_key(row[NAME_COL])
        sm = normalize_key(row[SUBSTRATE_COL])

        esm_emb, esm_mask = get_esm_feature(
            self.esm_dict, name
        )

        sm_feature = extract_sm_vector(
            self.sm_dict[sm], sm
        )

        return {
            "esm": torch.from_numpy(esm_emb),
            "mask": torch.from_numpy(esm_mask),
            "sm_feature": torch.from_numpy(sm_feature),
            "sm_conc": torch.tensor(
                [self.sm_norm[source_i]], dtype=torch.float32
            ),
            "enz_conc": torch.tensor(
                [self.enz_norm[source_i]], dtype=torch.float32
            ),
            "label": torch.tensor(
                self.labels[source_i], dtype=torch.float32
            )
        }


# ============================================================
# 7. 模型结构：ESM + SM + 双浓度分支
# ============================================================

class ConcentrationBranch(nn.Module):
    def __init__(self, hidden_dim=64, dropout=0.2):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU()
        )

    def forward(self, x):
        return self.net(x)


class ActivityRegressor(nn.Module):
    def __init__(
        self,
        esm_dim=1280,
        mol_dim=96,
        conc_dim=64,
        dropout=0.2
    ):
        super().__init__()

        # ESM 分支
        self.esm_proj = nn.Sequential(
            nn.Linear(esm_dim, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.GELU()
        )

        # 底物分支
        self.mol_proj = nn.Sequential(
            nn.Linear(mol_dim, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.GELU()
        )

        # 底物浓度分支
        self.sm_conc_branch = ConcentrationBranch(
            conc_dim, dropout
        )

        # 酶浓度分支
        self.enz_conc_branch = ConcentrationBranch(
            conc_dim, dropout
        )

        # ESM + SM + 交互特征 + 双浓度
        fusion_dim = 256 * 4 + conc_dim * 2

        self.fusion = nn.Sequential(
            nn.Linear(fusion_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(dropout),

            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(dropout),

            nn.Linear(128, 1)
        )

    def forward(self, esm, mask, sm_feature, sm_conc, enz_conc):
        # Masked Mean Pooling
        mask = (mask > 0).float().unsqueeze(-1)

        esm_sum = (esm * mask).sum(dim=1)
        valid_count = mask.sum(dim=1).clamp(min=1.0)
        esm_mean = esm_sum / valid_count

        esm_feature = self.esm_proj(esm_mean)
        mol_feature = self.mol_proj(sm_feature)

        # 两种分子特征的显式交互
        product_feature = esm_feature * mol_feature
        diff_feature = torch.abs(esm_feature - mol_feature)

        # 双浓度独立编码
        sm_conc_feature = self.sm_conc_branch(sm_conc)
        enz_conc_feature = self.enz_conc_branch(enz_conc)

        fused = torch.cat([
            esm_feature,
            mol_feature,
            product_feature,
            diff_feature,
            sm_conc_feature,
            enz_conc_feature
        ], dim=1)

        output = self.fusion(fused).squeeze(-1)
        return output


# ============================================================
# 8. 指标计算
# ============================================================

def calculate_metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)

    mse = np.mean((y_true - y_pred) ** 2)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(y_true - y_pred))
    bias = np.mean(y_pred - y_true)

    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 1e-12 else np.nan

    if len(y_true) > 1 and np.std(y_true) > 0 and np.std(y_pred) > 0:
        pearson = pearsonr(y_true, y_pred)[0]
        spearman = spearmanr(y_true, y_pred)[0]
    else:
        pearson = np.nan
        spearman = np.nan

    return {
        "MSE": float(mse),
        "RMSE": float(rmse),
        "MAE": float(mae),
        "R2": float(r2),
        "Pearson": float(pearson),
        "Spearman": float(spearman),
        "Bias": float(bias)
    }


def evaluate(model, loader, criterion):
    model.eval()

    total_loss = 0.0
    total_count = 0
    all_true = []
    all_pred = []

    with torch.no_grad():
        for batch in loader:
            esm = batch["esm"].to(DEVICE)
            mask = batch["mask"].to(DEVICE)
            sm_feature = batch["sm_feature"].to(DEVICE)
            sm_conc = batch["sm_conc"].to(DEVICE)
            enz_conc = batch["enz_conc"].to(DEVICE)
            label = batch["label"].to(DEVICE)

            # log1p 标签
            target = torch.log1p(label)

            pred = model(
                esm, mask, sm_feature, sm_conc, enz_conc
            )

            loss = criterion(pred, target)

            total_loss += loss.item() * len(label)
            total_count += len(label)

            all_true.append(label.cpu().numpy())
            all_pred.append(torch.expm1(pred).cpu().numpy())

    y_true = np.concatenate(all_true)
    y_pred = np.concatenate(all_pred)

    # 原始 Activity 空间
    original_metrics = calculate_metrics(y_true, y_pred)

    # log1p 空间
    log_true = np.log1p(np.maximum(y_true, 0))
    log_pred = np.log1p(np.maximum(y_pred, 0))
    log_metrics = calculate_metrics(log_true, log_pred)

    return (
        total_loss / max(total_count, 1),
        original_metrics,
        log_metrics,
        y_true,
        y_pred
    )


def print_metrics(title, original_metrics, log_metrics):
    print(f"\n========== {title} ==========")
    print("Original Activity:")
    for k, v in original_metrics.items():
        print(f"{k:12s}: {v:.6f}")

    print("\nlog1p(Activity):")
    for k, v in log_metrics.items():
        print(f"{k:12s}: {v:.6f}")


# ============================================================
# 9. 训练
# ============================================================

def train_one_epoch(model, loader, optimizer, criterion):
    model.train()

    total_loss = 0.0
    total_count = 0

    for batch in loader:
        esm = batch["esm"].to(DEVICE)
        mask = batch["mask"].to(DEVICE)
        sm_feature = batch["sm_feature"].to(DEVICE)
        sm_conc = batch["sm_conc"].to(DEVICE)
        enz_conc = batch["enz_conc"].to(DEVICE)
        label = batch["label"].to(DEVICE)

        target = torch.log1p(label)

        optimizer.zero_grad(set_to_none=True)

        pred = model(
            esm, mask, sm_feature, sm_conc, enz_conc
        )

        loss = criterion(pred, target)
        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(), GRAD_CLIP
        )

        optimizer.step()

        total_loss += loss.item() * len(label)
        total_count += len(label)

    return total_loss / max(total_count, 1)


# ============================================================
# 10. 主程序
# ============================================================

def main():
    set_seed(SEED)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("=" * 60)
    print("Activity 双浓度分支回归训练")
    print("=" * 60)
    print(f"Device: {DEVICE}")

    # 读取 CSV
    df = pd.read_csv(CSV_PATH)

    required_cols = [
        NAME_COL, SUBSTRATE_COL, LABEL_COL,
        SM_COL, ENZ_COL
    ]

    for col in required_cols:
        if col not in df.columns:
            raise KeyError(
                f"CSV 缺少列：{col}\n"
                f"当前 CSV 列名：{df.columns.tolist()}"
            )

    df[NAME_COL] = df[NAME_COL].astype(str).str.strip()
    df[SUBSTRATE_COL] = df[SUBSTRATE_COL].astype(str).str.strip()
    df[LABEL_COL] = pd.to_numeric(
        df[LABEL_COL], errors="coerce"
    )

    if df[LABEL_COL].isna().any():
        raise ValueError("Activity 列中存在缺失值或非数值")

    if (df[LABEL_COL] < 0).any():
        raise ValueError("Activity 存在负数，不能直接使用 log1p")

    print(f"\nCSV 样本数：{len(df)}")
    print(f"Activity 零值数量：{(df[LABEL_COL] == 0).sum()}")
    print(f"Activity 非零数量：{(df[LABEL_COL] > 0).sum()}")
    print(f"Activity 均值：{df[LABEL_COL].mean():.6f}")
    print(f"Activity 标准差：{df[LABEL_COL].std():.6f}")

    # 读取划分
    train_idx, val_idx, test_idx = load_splits(df)

    # 读取 PKL 特征
    esm_dict, sm_dict, sm_dim = load_all_features(df)

    # 浓度标准化
    sm_norm, enz_norm, concentration_stats = prepare_concentrations(
        df, train_idx
    )

    # Dataset
    train_dataset = ActivityDataset(
        df, train_idx, esm_dict, sm_dict, sm_norm, enz_norm
    )
    val_dataset = ActivityDataset(
        df, val_idx, esm_dict, sm_dict, sm_norm, enz_norm
    )
    test_dataset = ActivityDataset(
        df, test_idx, esm_dict, sm_dict, sm_norm, enz_norm
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available()
    )

    train_eval_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available()
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available()
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available()
    )

    # 初始化模型
    model = ActivityRegressor(
        esm_dim=ESM_DIM,
        mol_dim=sm_dim,
        conc_dim=CONC_HIDDEN_DIM,
        dropout=DROPOUT
    ).to(DEVICE)

    total_params = sum(
        p.numel() for p in model.parameters() if p.requires_grad
    )

    print(f"\nSM 特征维度：{sm_dim}")
    print(f"可训练参数量：{total_params:,}")

    # 损失函数
    criterion = nn.SmoothL1Loss(beta=0.5)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=6,
        min_lr=1e-6
    )

    best_val_loss = float("inf")
    best_epoch = 0
    patience_counter = 0

    best_model_path = os.path.join(
        OUTPUT_DIR, "best_model.pth"
    )

    history = []

    print("\n开始训练……")

    for epoch in range(1, EPOCHS + 1):
        train_loss = train_one_epoch(
            model, train_loader, optimizer, criterion
        )

        val_loss, val_original, val_log, _, _ = evaluate(
            model, val_loader, criterion
        )

        # 以验证集 log1p MAE 作为早停和模型选择指标
        monitor = val_log["MAE"]
        scheduler.step(monitor)

        current_lr = optimizer.param_groups[0]["lr"]

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_log_MAE": monitor,
            "val_original_MAE": val_original["MAE"],
            "val_original_R2": val_original["R2"],
            "lr": current_lr
        })

        print(
            f"Epoch [{epoch:03d}/{EPOCHS}] "
            f"Train Loss: {train_loss:.6f} | "
            f"Val Loss: {val_loss:.6f} | "
            f"Val logMAE: {monitor:.6f} | "
            f"Val MAE: {val_original['MAE']:.6f} | "
            f"Val R2: {val_original['R2']:.6f} | "
            f"LR: {current_lr:.2e}"
        )

        if monitor < best_val_loss - MIN_DELTA:
            best_val_loss = monitor
            best_epoch = epoch
            patience_counter = 0

            # 直接保存 state_dict，便于预测脚本 load_state_dict
            torch.save(model.state_dict(), best_model_path)

            print(
                f"  -> 保存最佳模型，"
                f"Val logMAE={best_val_loss:.6f}"
            )
        else:
            patience_counter += 1

        if patience_counter >= PATIENCE:
            print(
                f"\nEarly stopping：连续 {PATIENCE} 轮"
                f"验证指标没有改善。"
            )
            break

    # 保存训练记录和配置
    history_df = pd.DataFrame(history)
    history_df.to_csv(
        os.path.join(OUTPUT_DIR, "training_history.csv"),
        index=False
    )

    config = {
        "ESM_DIM": ESM_DIM,
        "ESM_MAX_LEN": ESM_MAX_LEN,
        "SM_DIM": sm_dim,
        "CONC_HIDDEN_DIM": CONC_HIDDEN_DIM,
        "DROPOUT": DROPOUT,
        "BATCH_SIZE": BATCH_SIZE,
        "LEARNING_RATE": LEARNING_RATE,
        "WEIGHT_DECAY": WEIGHT_DECAY,
        "SEED": SEED,
        "concentration_stats": concentration_stats
    }

    with open(
        os.path.join(OUTPUT_DIR, "training_config.json"),
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(config, f, indent=4, ensure_ascii=False)

    print("\n" + "=" * 60)
    print(f"训练结束，最佳 Epoch：{best_epoch}")
    print(f"最佳验证集 logMAE：{best_val_loss:.6f}")
    print(f"最佳模型：{best_model_path}")
    print("=" * 60)

    # 加载最佳模型
    model.load_state_dict(
        torch.load(best_model_path, map_location=DEVICE)
    )

    # 最终 Train / Val / Test 评价
    for name, loader in [
        ("TRAIN", train_eval_loader),
        ("VAL", val_loader),
        ("TEST", test_loader)
    ]:
        loss, original_metrics, log_metrics, y_true, y_pred = evaluate(
            model, loader, criterion
        )

        print(f"\n{name} Loss: {loss:.6f}")
        print_metrics(name, original_metrics, log_metrics)

        # 保存预测结果
        if name == "TEST":
            result_df = pd.DataFrame({
                "Activity_true": y_true,
                "Activity_pred": y_pred,
                "Absolute_Error": np.abs(y_true - y_pred),
                "log1p_true": np.log1p(y_true),
                "log1p_pred": np.log1p(np.maximum(y_pred, 0))
            })

            result_df.to_csv(
                os.path.join(OUTPUT_DIR, "test_predictions.csv"),
                index=False
            )

    print("\n全部完成。")
    print(f"输出目录：{OUTPUT_DIR}")


if __name__ == "__main__":
    main()
