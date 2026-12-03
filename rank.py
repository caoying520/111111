
# -*- coding: utf-8 -*-
"""
Activity Regression Prediction
ESM2: NPY + Memmap
MolFormer: PKL
Concentration: SM + ENZ
Output: Activity prediction CSV
"""

import os
import gc
import json
import pickle
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader


# ============================================================
# 1. 路径配置
# ============================================================

MODEL_DIR = (
    "/data/caoying/softwares/酶R2/enzyme_交接20260609/"
    "微调/KRD/13K/重新训练/model_浓度/权重为2.5_16_64/"
    "model_Activity_regression_v2"
)

MODEL_PATH = os.path.join(MODEL_DIR, "best_model.pth")

NORM_PATH = os.path.join(
    MODEL_DIR, "concentration_normalization.pkl"
)

# ESM2 NPY目录
ESM_DIR = (
    "/data/caoying/softwares/酶R2/enzyme_交接20260609/"
    "微调/测试/data/ESM_10k_memmap"
)

ESM_EMB_PATH = os.path.join(ESM_DIR, "emb.npy")
ESM_MASK_PATH = os.path.join(ESM_DIR, "mask.npy")
ESM_NAMES_PATH = os.path.join(ESM_DIR, "names.json")

# MolFormer PKL
MOL_PKL = (
    "/data/caoying/softwares/酶R2/enzyme_交接20260609/"
    "微调/测试/data/96SM_std.pkl"
)

# 待预测数据
INPUT_CSV = (
    "/data/caoying/softwares/酶R2/enzyme_交接20260609/"
    "微调/测试/data/10000X96SM_std.csv"
)

# 输出结果
OUTPUT_CSV = os.path.join(
    MODEL_DIR, "10000X96SM_Activity_predictions.csv"
)


# ============================================================
# 2. 预测参数
# ============================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

BATCH_SIZE = 32
NUM_WORKERS = 0

ESM_DIM = 1280
MOL_DIM = 768
MAX_LEN = 400

# 输入数据中的名称列
ENZYME_COL = "Name"
SUBSTRATE_COL = "SM"

# 预测值是否限制为非负
# Activity标签本身非负，建议开启
CLIP_PRED_TO_ZERO = True

# 模型训练时使用的是 log1p(Activity)
# 如果训练时不是 log1p，必须修改反变换方式
PREDICTION_TRANSFORM = "log1p"


# ============================================================
# 3. 加载浓度归一化参数
# ============================================================

print("\nLoading concentration normalization...")

with open(NORM_PATH, "rb") as f:
    norm_info = pickle.load(f)


def get_norm_value(info, keys, default=None):
    """兼容不同的归一化参数字段名称。"""

    for key in keys:
        if key in info:
            return info[key]

    return default


SM_LOG_MEAN = float(get_norm_value(
    norm_info,
    ["SM_LOG10_M_MEAN", "SM_LOG_MEAN"]
))

SM_LOG_STD = float(get_norm_value(
    norm_info,
    ["SM_LOG10_M_STD", "SM_LOG_STD"]
))

ENZ_LOG_MEAN = float(get_norm_value(
    norm_info,
    ["ENZ_LOG10_M_MEAN", "ENZ_LOG_MEAN"]
))

ENZ_LOG_STD = float(get_norm_value(
    norm_info,
    ["ENZ_LOG10_M_STD", "ENZ_LOG_STD"]
))

# 归一化标准差必须大于0
if SM_LOG_STD <= 0 or ENZ_LOG_STD <= 0:
    raise ValueError("浓度归一化标准差必须大于0")

# 优先使用归一化文件中保存的列名和单位
SM_COL = get_norm_value(
    norm_info,
    ["SM_COL", "sm_col"],
    "SM loading (mM)"
)

ENZ_COL = get_norm_value(
    norm_info,
    ["ENZ_COL", "enz_col"],
    "Enzyme Loading(mM)"
)

SM_UNIT = str(get_norm_value(
    norm_info,
    ["SM_UNIT", "sm_unit"],
    "mM"
)).strip()

ENZ_UNIT = str(get_norm_value(
    norm_info,
    ["ENZ_UNIT", "enz_unit"],
    "nM"
)).strip()

print("SM mean:", SM_LOG_MEAN)
print("SM std:", SM_LOG_STD)
print("ENZ mean:", ENZ_LOG_MEAN)
print("ENZ std:", ENZ_LOG_STD)
print("SM column:", SM_COL, "unit:", SM_UNIT)
print("ENZ column:", ENZ_COL, "unit:", ENZ_UNIT)


# ============================================================
# 4. 浓度单位转换
# ============================================================

UNIT_TO_M = {
    "M": 1.0,
    "m": 1.0,
    "mM": 1e-3,
    "uM": 1e-6,
    "μM": 1e-6,
    "µM": 1e-6,
    "nM": 1e-9,
    "pM": 1e-12
}


def concentration_to_log10_m(values, unit):

    unit = str(unit).strip()

    if unit not in UNIT_TO_M:
        raise ValueError(
            f"不支持的浓度单位：{unit}。"
            "如果输入为g/L，需要按照训练时的分子量换算方法处理。"
        )

    values = np.asarray(values, dtype=np.float64)

    if not np.isfinite(values).all():
        raise ValueError("浓度数据存在NaN或Inf")

    if np.any(values <= 0):
        raise ValueError(
            f"浓度必须大于0，当前单位：{unit}"
        )

    molar = values * UNIT_TO_M[unit]

    return np.log10(molar)


def normalize_concentration(values, unit, mean, std):

    log_values = concentration_to_log10_m(values, unit)

    normalized = (log_values - mean) / std

    return normalized.astype(np.float32)


# ============================================================
# 5. 加载ESM2 NPY Memmap
# ============================================================

print("\nLoading ESM2 NPY...")

esm_emb = np.load(
    ESM_EMB_PATH,
    mmap_mode="r"
)

esm_mask = np.load(
    ESM_MASK_PATH,
    mmap_mode="r"
)

with open(ESM_NAMES_PATH, "r", encoding="utf-8") as f:
    esm_names = json.load(f)

name_to_idx = {
    str(name).strip(): i
    for i, name in enumerate(esm_names)
}

if esm_emb.ndim != 3:
    raise ValueError(f"ESM维度错误：{esm_emb.shape}")

if esm_emb.shape[1:] != (MAX_LEN, ESM_DIM):
    raise ValueError(f"ESM Embedding形状错误：{esm_emb.shape}")

if esm_mask.shape != esm_emb.shape[:2]:
    raise ValueError(f"ESM Mask形状错误：{esm_mask.shape}")

if len(esm_names) != esm_emb.shape[0]:
    raise ValueError("ESM名称数量与Embedding数量不一致")

print("ESM数量:", len(esm_names))
print("ESM shape:", esm_emb.shape)
print("Mask shape:", esm_mask.shape)


# ============================================================
# 6. 加载MolFormer PKL
# ============================================================

print("\nLoading MolFormer PKL...")

with open(MOL_PKL, "rb") as f:
    mol_dict = pickle.load(f)

print("MolFormer数量:", len(mol_dict))


def get_mol_item(sm_name):

    key = str(sm_name).strip()

    if key not in mol_dict:
        raise KeyError(
            f"找不到MolFormer特征：{key}"
        )

    item = mol_dict[key]

    # 兼容不同PKL存储格式
    if isinstance(item, dict):

        for k in ["embedding", "emb", "features", "feature"]:
            if k in item:
                item = item[k]
                break

    if isinstance(item, torch.Tensor):
        mol = item.detach().cpu().float().reshape(-1)

    else:
        mol = torch.as_tensor(
            np.asarray(item),
            dtype=torch.float32
        ).reshape(-1)

    if mol.numel() != MOL_DIM:
        raise ValueError(
            f"MolFormer维度错误：{key}, "
            f"实际维度={mol.numel()}, 预期={MOL_DIM}"
        )

    return mol


# ============================================================
# 7. ESM特征读取
# ============================================================

# 缓存已经读取过的酶特征
# 同一酶对应多个底物时，不重复从磁盘读取
esm_cache = {}


def get_esm_item(name):

    key = str(name).strip()

    if key in esm_cache:
        return esm_cache[key]

    if key not in name_to_idx:
        raise KeyError(
            f"找不到ESM特征：{key}"
        )

    idx = name_to_idx[key]

    emb = torch.from_numpy(
        np.array(
            esm_emb[idx],
            dtype=np.float32,
            copy=True
        )
    )

    mask = torch.from_numpy(
        np.array(
            esm_mask[idx],
            dtype=np.bool_,
            copy=True
        )
    )

    if emb.shape != (MAX_LEN, ESM_DIM):
        raise ValueError(
            f"{key} ESM维度错误：{emb.shape}"
        )

    if mask.shape != (MAX_LEN,):
        raise ValueError(
            f"{key} Mask维度错误：{mask.shape}"
        )

    esm_cache[key] = (emb, mask)

    return emb, mask


# ============================================================
# 8. ActivityRegressor模型
# ============================================================

class ActivityRegressor(nn.Module):

    def __init__(
        self,
        esm_dim=1280,
        mol_dim=768,
        dropout=0.2
    ):

        super().__init__()

        # ESM分支
        self.esm_proj = nn.Sequential(
            nn.Linear(esm_dim, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(dropout),

            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.GELU()
        )

        # MolFormer分支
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
        self.sm_proj = nn.Sequential(
            nn.Linear(1, 64),
            nn.GELU(),
            nn.Linear(64, 64),
            nn.GELU()
        )

        # 酶浓度分支
        self.enz_proj = nn.Sequential(
            nn.Linear(1, 64),
            nn.GELU(),
            nn.Linear(64, 64),
            nn.GELU()
        )

        # 融合层
        # ESM 256
        # MolFormer 256
        # 乘法交互 256
        # 绝对差交互 256
        # SM浓度 64
        # ENZ浓度 64
        # 总维度 1152

        self.fusion = nn.Sequential(
            nn.Linear(1152, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(dropout),

            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(dropout)
        )

        self.fc_out = nn.Linear(128, 1)

    def forward(
        self,
        esm,
        esm_mask,
        mol,
        sm_conc,
        enz_conc
    ):

        # ESM Mask Mean Pooling
        esm_mask = esm_mask.float()

        esm_pooled = (
            (esm * esm_mask.unsqueeze(-1)).sum(dim=1)
            /
            esm_mask.sum(dim=1, keepdim=True).clamp_min(1.0)
        )

        # 特征投影
        esm_feature = self.esm_proj(esm_pooled)

        mol_feature = self.mol_proj(mol)

        sm_feature = self.sm_proj(sm_conc)

        enz_feature = self.enz_proj(enz_conc)

        # 两种分子特征交互
        interaction_mul = esm_feature * mol_feature

        interaction_abs = torch.abs(
            esm_feature - mol_feature
        )

        # 特征融合
        fusion_feature = torch.cat(
            [
                esm_feature,
                mol_feature,
                interaction_mul,
                interaction_abs,
                sm_feature,
                enz_feature
            ],
            dim=1
        )

        x = self.fusion(fusion_feature)

        output = self.fc_out(x)

        return output.squeeze(-1)


# ============================================================
# 9. 加载训练好的模型权重
# ============================================================

print("\nLoading Activity model...")

model = ActivityRegressor(
    esm_dim=ESM_DIM,
    mol_dim=MOL_DIM,
    dropout=0.2
).to(DEVICE)


checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE
)

# 兼容不同checkpoint格式
if isinstance(checkpoint, dict):

    if "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]

    elif "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]

    else:
        state_dict = checkpoint

else:
    state_dict = checkpoint

# 处理DataParallel保存的module前缀
if any(k.startswith("module.") for k in state_dict.keys()):

    state_dict = {
        k.replace("module.", "", 1): v
        for k, v in state_dict.items()
    }

# 严格加载，防止部分权重未加载却继续预测
model.load_state_dict(
    state_dict,
    strict=True
)

model.eval()

print("模型权重加载成功！")


# ============================================================
# 10. 读取预测数据
# ============================================================

print("\nReading prediction CSV...")

df = pd.read_csv(INPUT_CSV)

required_cols = [
    ENZYME_COL,
    SUBSTRATE_COL,
    SM_COL,
    ENZ_COL
]

for col in required_cols:

    if col not in df.columns:
        raise ValueError(
            f"预测CSV缺少必要列：{col}"
        )

if df[required_cols].isna().any().any():
    raise ValueError(
        "预测数据的酶名称、底物名称或浓度存在空值"
    )

df[ENZYME_COL] = df[ENZYME_COL].astype(str).str.strip()
df[SUBSTRATE_COL] = df[SUBSTRATE_COL].astype(str).str.strip()

# 检查ESM名称
missing_enz = sorted(
    set(df[ENZYME_COL]) - set(name_to_idx)
)

if missing_enz:
    raise ValueError(
        f"有{len(missing_enz)}种酶缺少ESM特征。"
        f"示例：{missing_enz[:10]}"
    )

# 检查MolFormer名称
missing_sm = sorted(
    set(df[SUBSTRATE_COL]) - set(mol_dict.keys())
)

if missing_sm:
    raise ValueError(
        f"有{len(missing_sm)}种底物缺少MolFormer特征。"
        f"示例：{missing_sm[:10]}"
    )

print("待预测数据行数:", len(df))
print("酶种类:", df[ENZYME_COL].nunique())
print("底物种类:", df[SUBSTRATE_COL].nunique())


# ============================================================
# 11. 浓度归一化
# ============================================================

sm_values = normalize_concentration(
    df[SM_COL].to_numpy(),
    SM_UNIT,
    SM_LOG_MEAN,
    SM_LOG_STD
)

enz_values = normalize_concentration(
    df[ENZ_COL].to_numpy(),
    ENZ_UNIT,
    ENZ_LOG_MEAN,
    ENZ_LOG_STD
)

if not np.isfinite(sm_values).all():
    raise ValueError("SM浓度归一化后存在NaN或Inf")

if not np.isfinite(enz_values).all():
    raise ValueError("ENZ浓度归一化后存在NaN或Inf")


# ============================================================
# 12. 构建批量预测数据集
# ============================================================

class PredictionDataset(Dataset):

    def __init__(self, dataframe, sm_values, enz_values):

        self.df = dataframe.reset_index(drop=True)

        self.sm_values = sm_values
        self.enz_values = enz_values

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):

        row = self.df.iloc[idx]

        enzyme_name = row[ENZYME_COL]
        substrate_name = row[SUBSTRATE_COL]

        esm, mask = get_esm_item(enzyme_name)

        mol = get_mol_item(substrate_name)

        sm_conc = torch.tensor(
            [self.sm_values[idx]],
            dtype=torch.float32
        )

        enz_conc = torch.tensor(
            [self.enz_values[idx]],
            dtype=torch.float32
        )

        return (
            esm,
            mask,
            mol,
            sm_conc,
            enz_conc
        )


dataset = PredictionDataset(
    df,
    sm_values,
    enz_values
)

loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=(DEVICE.type == "cuda")
)


# ============================================================
# 13. 批量预测
# ============================================================

print("\nStart Activity prediction...")

pred_log_list = []

model.eval()

with torch.inference_mode():

    for batch in tqdm(loader, desc="Predict"):

        esm, mask, mol, sm_conc, enz_conc = batch

        esm = esm.to(DEVICE, non_blocking=True)
        mask = mask.to(DEVICE, non_blocking=True)

        mol = mol.to(DEVICE, non_blocking=True)

        sm_conc = sm_conc.to(
            DEVICE,
            non_blocking=True
        )

        enz_conc = enz_conc.to(
            DEVICE,
            non_blocking=True
        )

        pred_log = model(
            esm,
            mask,
            mol,
            sm_conc,
            enz_conc
        )

        pred_log_list.append(
            pred_log.detach().cpu().numpy()
        )


pred_log = np.concatenate(
    pred_log_list,
    axis=0
)


# ============================================================
# 14. 还原Activity
# ============================================================

if PREDICTION_TRANSFORM == "log1p":

    pred_activity = np.expm1(pred_log)

elif PREDICTION_TRANSFORM == "log10_1p":

    pred_activity = np.power(10.0, pred_log) - 1.0

else:

    raise ValueError(
        f"未知预测变换方式：{PREDICTION_TRANSFORM}"
    )

if CLIP_PRED_TO_ZERO:

    pred_activity = np.maximum(
        pred_activity,
        0.0
    )


# ============================================================
# 15. 保存预测结果
# ============================================================

df["Predicted_Activity_log"] = pred_log

df["Predicted_Activity"] = pred_activity

os.makedirs(
    os.path.dirname(OUTPUT_CSV),
    exist_ok=True
)

df.to_csv(
    OUTPUT_CSV,
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# 16. 结果检查
# ============================================================

print("\n========== Prediction Summary ==========")

print("预测总数:", len(pred_activity))

print("预测均值:", np.mean(pred_activity))

print("预测中位数:", np.median(pred_activity))

print("预测最小值:", np.min(pred_activity))

print("预测最大值:", np.max(pred_activity))

print("预测为0的数量:", np.sum(pred_activity == 0))

print("预测为正值的数量:", np.sum(pred_activity > 0))

print("\n预测结果前10条：")

print(
    df[
        [
            ENZYME_COL,
            SUBSTRATE_COL,
            "Predicted_Activity"
        ]
    ].head(10)
)

print("\n结果保存位置:")
print(OUTPUT_CSV)

print("========================================")

# 清理
del loader, dataset
gc.collect()

if DEVICE.type == "cuda":
    torch.cuda.empty_cache()

print("\nActivity prediction completed!")
