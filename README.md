
# -*- coding: utf-8 -*-
"""
Activity regression prediction
- ESM2 + MolFormer pretrained embeddings
- Dual concentration branches
- Same architecture and normalization as training
- Output: Activity_pred
"""

import os
import pickle
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader


# ============================================================
# 1. 路径配置：修改这里
# ============================================================

BASE_DIR = "/data/caoying/softwares/酶R2/enzyme_交接20260609/微调/KRD/13K"

ESM_PKL = os.path.join(BASE_DIR, "ESM_144KRD2.pkl")
MOL_PKL = os.path.join(BASE_DIR, "SM96_std.pkl")

# 必须指向训练时生成的模型目录
MODEL_DIR = os.path.join(
    BASE_DIR,
    "重新训练",
    "model_16_64",
    "model_Activity_regression_v2_640"
)

MODEL_PATH = os.path.join(MODEL_DIR, "best_model.pth")
NORM_PATH = os.path.join(MODEL_DIR, "concentration_normalization.pkl")

# 待预测数据
PREDICT_CSV = "/data/caoying/softwares/酶R2/enzyme_交接20260609/new_data_test/predict_data.csv"

# 预测结果
OUTPUT_CSV = os.path.join(
    MODEL_DIR,
    "prediction_results.csv"
)


# ============================================================
# 2. 数据列配置
# ============================================================

ENZYME_COL = "Name"
SMILES_COL = "SM"

# 如果设为 None，自动从常见列名中识别
SM_COL = None
ENZ_COL = None

BATCH_SIZE = 64
NUM_WORKERS = 0

DROPOUT = 0.20
DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# 3. 读取 PKL
# ============================================================

def load_pkl(path):
    if not os.path.isfile(path):
        raise FileNotFoundError(f"文件不存在：{path}")

    with open(path, "rb") as f:
        data = pickle.load(f)

    if not isinstance(data, dict):
        raise TypeError(f"PKL 格式不是 dict：{path}")

    print(f"读取完成：{path}，条目数={len(data)}")
    return data


def get_esm_item(esm_dict, name):
    key = str(name)

    if key not in esm_dict:
        raise KeyError(f"ESM 特征缺失：Name={key}")

    item = esm_dict[key]

    if isinstance(item, dict):
        emb = item.get(
            "emb",
            item.get("embedding", item.get("features"))
        )
        mask = item.get("mask", None)

    elif isinstance(item, (tuple, list)) and len(item) >= 2:
        emb, mask = item[0], item[1]

    else:
        emb, mask = item, None

    emb = torch.as_tensor(emb, dtype=torch.float32)

    if emb.ndim != 2:
        raise ValueError(
            f"ESM embedding 必须是 [L,D]，实际：{tuple(emb.shape)}"
        )

    if mask is None:
        mask = torch.ones(emb.shape[0], dtype=torch.long)
    else:
        mask = torch.as_tensor(mask).long().reshape(-1)

    L = min(emb.shape[0], mask.shape[0])

    return emb[:L], mask[:L]


def get_mol_item(mol_dict, smiles):
    key = str(smiles)

    if key not in mol_dict:
        raise KeyError(f"MolFormer 特征缺失：SM={key}")

    item = mol_dict[key]

    if isinstance(item, dict):
        item = item.get(
            "emb",
            item.get("embedding", item.get("features"))
        )

    feat = torch.as_tensor(
        item, dtype=torch.float32
    ).reshape(-1)

    return feat


# ============================================================
# 4. 浓度列识别与处理
# ============================================================

def find_column(df, explicit, candidates, description):
    if explicit is not None:
        if explicit not in df.columns:
            raise KeyError(
                f"{description} 列不存在：{explicit}"
            )
        return explicit

    for col in candidates:
        if col in df.columns:
            return col

    raise KeyError(
        f"无法识别{description}列。\n"
        f"尝试列名：{candidates}\n"
        f"实际列名：{list(df.columns)}"
    )


def concentration_to_molar(values, unit):
    values = pd.to_numeric(
        values, errors="coerce"
    ).fillna(0.0).astype(float)

    factors = {
        "M": 1.0,
        "mM": 1e-3,
        "uM": 1e-6,
        "μM": 1e-6,
        "nM": 1e-9
    }

    if unit not in factors:
        raise ValueError(f"不支持的浓度单位：{unit}")

    return values.clip(lower=0.0) * factors[unit]


def prepare_concentrations(df, norm):
    sm_col = norm["SM_COL"]
    enz_col = norm["ENZ_COL"]

    sm_unit = norm["SM_UNIT"]
    enz_unit = norm["ENZ_UNIT"]

    for col in [sm_col, enz_col]:
        if col not in df.columns:
            raise KeyError(
                f"预测 CSV 缺少浓度列：{col}\n"
                f"当前列名：{list(df.columns)}"
            )

    # 与训练代码保持完全一致
    sm_m = concentration_to_molar(
        df[sm_col], sm_unit
    )

    enz_m = concentration_to_molar(
        df[enz_col], enz_unit
    )

    sm_log = np.log10(
        sm_m.clip(lower=1e-15)
    )

    enz_log = np.log10(
        enz_m.clip(lower=1e-15)
    )

    # 必须使用训练集保存的均值和标准差
    sm_norm = (
        sm_log - norm["SM_LOG10_M_MEAN"]
    ) / norm["SM_LOG10_M_STD"]

    enz_norm = (
        enz_log - norm["ENZ_LOG10_M_MEAN"]
    ) / norm["ENZ_LOG10_M_STD"]

    return (
        sm_norm.to_numpy(dtype=np.float32),
        enz_norm.to_numpy(dtype=np.float32)
    )


# ============================================================
# 5. Dataset 和动态长度 Padding
# ============================================================

class PredictDataset(Dataset):
    def __init__(
        self,
        df,
        esm_dict,
        mol_dict,
        sm_norm,
        enz_norm
    ):
        self.df = df.reset_index(drop=True)
        self.esm_dict = esm_dict
        self.mol_dict = mol_dict
        self.sm_norm = sm_norm
        self.enz_norm = enz_norm

        self.names = self.df[ENZYME_COL].astype(str).tolist()
        self.smiles = self.df[SMILES_COL].astype(str).tolist()

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        emb, mask = get_esm_item(
            self.esm_dict, self.names[i]
        )

        mol = get_mol_item(
            self.mol_dict, self.smiles[i]
        )

        return (
            emb,
            mask,
            mol,
            torch.tensor(
                [self.sm_norm[i]], dtype=torch.float32
            ),
            torch.tensor(
                [self.enz_norm[i]], dtype=torch.float32
            )
        )


def collate_fn(batch):
    embs, masks, mols, sms, enzs = zip(*batch)

    max_len = max(x.shape[0] for x in embs)
    esm_dim = embs[0].shape[1]

    padded_embs = torch.zeros(
        len(batch), max_len, esm_dim,
        dtype=torch.float32
    )

    padded_masks = torch.zeros(
        len(batch), max_len,
        dtype=torch.bool
    )

    for i, (emb, mask) in enumerate(zip(embs, masks)):
        L = min(emb.shape[0], mask.shape[0], max_len)
        padded_embs[i, :L] = emb[:L]
        padded_masks[i, :L] = mask[:L].bool()

    return (
        padded_embs,
        padded_masks,
        torch.stack(mols),
        torch.stack(sms),
        torch.stack(enzs)
    )


# ============================================================
# 6. 模型：必须与训练代码一致
# ============================================================

class ActivityRegressor(nn.Module):
    def __init__(
        self,
        esm_dim=1280,
        mol_dim=768,
        dropout=0.2
    ):
        super().__init__()

        self.esm_proj = nn.Sequential(
            nn.Linear(esm_dim, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.GELU()
        )

        self.mol_proj = nn.Sequential(
            nn.Linear(mol_dim, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.GELU()
        )

        self.sm_proj = nn.Sequential(
            nn.Linear(1, 64),
            nn.GELU(),
            nn.Linear(64, 64),
            nn.GELU()
        )

        self.enz_proj = nn.Sequential(
            nn.Linear(1, 64),
            nn.GELU(),
            nn.Linear(64, 64),
            nn.GELU()
        )

        self.fusion = nn.Sequential(
            nn.Linear(1152, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1)
        )

    def forward(
        self,
        esm_emb,
        esm_mask,
        mol_feat,
        sm_conc,
        enz_conc
    ):
        # 与训练代码一致：先逐残基投影，再 Masked Mean Pooling
        esm_token = self.esm_proj(esm_emb)

        mask = esm_mask.unsqueeze(-1).to(
            esm_token.dtype
        )

        esm_pool = (
            (esm_token * mask).sum(dim=1)
            / mask.sum(dim=1).clamp_min(1.0)
        )

        mol = self.mol_proj(mol_feat)
        sm = self.sm_proj(sm_conc)
        enz = self.enz_proj(enz_conc)

        interaction_mul = esm_pool * mol
        interaction_abs = torch.abs(esm_pool - mol)

        fused = torch.cat(
            [
                esm_pool,
                mol,
                interaction_mul,
                interaction_abs,
                sm,
                enz
            ],
            dim=-1
        )

        return self.fusion(fused).squeeze(-1)


# ============================================================
# 7. 预测
# ============================================================

@torch.no_grad()
def predict(model, loader):
    model.eval()
    predictions = []

    for esm, mask, mol, sm, enz in loader:
        esm = esm.to(DEVICE)
        mask = mask.to(DEVICE)
        mol = mol.to(DEVICE)
        sm = sm.to(DEVICE)
        enz = enz.to(DEVICE)

        pred_log = model(
            esm, mask, mol, sm, enz
        )

        # 训练目标为 log1p(Activity)，还原到原始 Activity
        pred_activity = torch.expm1(pred_log).clamp(min=0.0)

        predictions.extend(
            pred_activity.cpu().numpy().tolist()
        )

    return np.asarray(predictions, dtype=np.float64)


# ============================================================
# 8. 主程序
# ============================================================

def main():
    print("=" * 60)
    print("Activity 双浓度分支模型预测")
    print("=" * 60)

    print("Device:", DEVICE)

    # 检查文件
    required_files = [
        PREDICT_CSV,
        ESM_PKL,
        MOL_PKL,
        MODEL_PATH,
        NORM_PATH
    ]

    for path in required_files:
        if not os.path.isfile(path):
            raise FileNotFoundError(
                f"文件不存在：{path}"
            )

    # 读取数据
    df = pd.read_csv(PREDICT_CSV)
    df.columns = df.columns.astype(str).str.strip()

    required_cols = [ENZYME_COL, SMILES_COL]

    for col in required_cols:
        if col not in df.columns:
            raise KeyError(
                f"预测数据缺少列：{col}\n"
                f"当前列名：{df.columns.tolist()}"
            )

    df[ENZYME_COL] = df[ENZYME_COL].astype(str)
    df[SMILES_COL] = df[SMILES_COL].astype(str)

    print(f"待预测样本数：{len(df)}")

    # 读取特征
    print("\n加载 ESM 特征...")
    esm_dict = load_pkl(ESM_PKL)

    print("加载 MolFormer 特征...")
    mol_dict = load_pkl(MOL_PKL)

    # 读取训练集浓度标准化参数
    with open(NORM_PATH, "rb") as f:
        norm = pickle.load(f)

    print("\n训练时浓度标准化参数：")
    print(norm)

    # 检查浓度列
    sm_col = find_column(
        df,
        SM_COL,
        [
            norm["SM_COL"],
            "SM loading (mM)",
            "SM Loading (mM)",
            "Substrate loading (mM)",
            "Substrate Loading (mM)",
            "SM Loading(mM)",
            "底物浓度(mM)",
            "底物浓度",
            "SM loading (nM)",
            "SM Loading (nM)"
        ],
        "底物浓度"
    )

    enz_col = find_column(
        df,
        ENZ_COL,
        [
            norm["ENZ_COL"],
            "Enzyme Loading(nM)",
            "Enzyme Loading (nM)",
            "Enzyme loading (nM)",
            "Enzyme concentration (nM)",
            "酶浓度(nM)",
            "酶浓度",
            "Enzyme Loading (mM)",
            "Enzyme loading (mM)",
            "Enzyme Loading(mM)"
        ],
        "酶浓度"
    )

    # 确保使用训练时的浓度列
    if sm_col != norm["SM_COL"]:
        raise ValueError(
            f"训练使用的底物浓度列为 {norm['SM_COL']}，"
            f"当前识别为 {sm_col}，请检查输入数据。"
        )

    if enz_col != norm["ENZ_COL"]:
        raise ValueError(
            f"训练使用的酶浓度列为 {norm['ENZ_COL']}，"
            f"当前识别为 {enz_col}，请检查输入数据。"
        )

    print(f"\n底物浓度列：{sm_col} ({norm['SM_UNIT']})")
    print(f"酶浓度列：{enz_col} ({norm['ENZ_UNIT']})")

    # 浓度标准化
    sm_norm, enz_norm = prepare_concentrations(
        df, norm
    )

    # 检查特征覆盖
    missing_esm = sorted(
        set(df[ENZYME_COL]) - set(esm_dict.keys())
    )

    missing_mol = sorted(
        set(df[SMILES_COL]) - set(mol_dict.keys())
    )

    if missing_esm:
        raise KeyError(
            f"有 {len(missing_esm)} 个酶缺少 ESM 特征，"
            f"示例：{missing_esm[:5]}"
        )

    if missing_mol:
        raise KeyError(
            f"有 {len(missing_mol)} 个底物缺少 MolFormer 特征，"
            f"示例：{missing_mol[:5]}"
        )

    print("\nESM / MolFormer 特征覆盖检查通过。")

    # 自动读取特征维度
    esm_example, _ = get_esm_item(
        esm_dict, df.iloc[0][ENZYME_COL]
    )

    mol_example = get_mol_item(
        mol_dict, df.iloc[0][SMILES_COL]
    )

    esm_dim = int(esm_example.shape[-1])
    mol_dim = int(mol_example.numel())

    print(f"ESM 特征维度：{esm_dim}")
    print(f"MolFormer 特征维度：{mol_dim}")

    # Dataset
    dataset = PredictDataset(
        df,
        esm_dict,
        mol_dict,
        sm_norm,
        enz_norm
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        collate_fn=collate_fn,
        pin_memory=(DEVICE.type == "cuda")
    )

    # 初始化模型
    model = ActivityRegressor(
        esm_dim=esm_dim,
        mol_dim=mol_dim,
        dropout=DROPOUT
    ).to(DEVICE)

    # 加载训练权重
    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE
    )

    if "model_state_dict" not in checkpoint:
        raise KeyError(
            "best_model.pth 中没有 model_state_dict，"
            "请确认使用的是对应训练脚本保存的模型。"
        )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    print(
        f"\n成功加载模型：{MODEL_PATH}"
    )

    if "epoch" in checkpoint:
        print(f"最佳训练 Epoch：{checkpoint['epoch']}")

    # 预测
    print("\n开始预测...")
    pred = predict(model, loader)

    # 保存结果
    result_df = df.copy()
    result_df["Activity_pred"] = pred
    result_df["Activity_pred_log1p"] = np.log1p(pred)

    result_df.to_csv(
        OUTPUT_CSV,
        index=False,
        encoding="utf-8-sig"
    )

    print("\n预测完成！")
    print(f"预测样本数：{len(result_df)}")
    print(f"预测结果保存至：{OUTPUT_CSV}")

    print("\n预测结果统计：")
    print(result_df["Activity_pred"].describe())

    print("\n预测结果前10条：")
    print(
        result_df[
            [ENZYME_COL, SMILES_COL, "Activity_pred"]
        ].head(10)
    )


if __name__ == "__main__":
    main()
