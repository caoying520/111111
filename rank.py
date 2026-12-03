# -*- coding: utf-8 -*-
"""
Activity 回归模型推理脚本
输入 CSV 必须包含四列：
Name, SM, SM loading (g/L), Enzyme loading (g/L)

特征 PKL：
  ESM_PKL: {Name: {"emb": (L,1280), "mask": (L,)}}
  MOL_PKL: {SMILES: (768,)}
模型文件：
  best_regression.pth
归一化参数：
  scaler.json（训练脚本生成，禁止在候选数据上重新计算）
"""

import os
import pickle
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader


# ============================================================
# 1. 路径与参数：按实际文件位置修改
# ============================================================

INPUT_CSV = "/data/caoying/softwares/酶R2/enzyme_交接20260609/微调/测试/data/110KRD_96SM_浓度_分子量_std.csv"

ESM_PKL = "/data/caoying/softwares/酶R2/enzyme_交接20260609/new_data_test/esm_110.pkl"
MOL_PKL = "/data/caoying/softwares/酶R2/enzyme_交接20260609/new_data_test/SM96_std.pkl"

MODEL_DIR = "/data/caoying/softwares/酶R2/enzyme_交接20260609/微调/KRD/model_Activity_rank_reg"
MODEL_PATH = os.path.join(MODEL_DIR, "best_regression.pth")
SCALER_PATH = os.path.join(MODEL_DIR, "scaler.json")

OUTPUT_DIR = os.path.join(MODEL_DIR, "110KRD_96SM_浓度_分子量")
os.makedirs(OUTPUT_DIR, exist_ok=True)

BATCH_SIZE = 512
NUM_WORKERS = 4

NAME_COL = "Name"
SM_COL = "SM"
SM_LOADING_COL = "SM loading (g/L)"
ENZ_LOADING_COL = "Enzyme loading (g/L)"


# ============================================================
# 2. 模型结构：必须与训练脚本完全一致
# ============================================================

class EnzymeSubstrateRegressor(nn.Module):

    def __init__(
        self,
        esm_dim=1280,
        mol_dim=768,
        dropout=0.1,
        hidden_dim=256
    ):
        super().__init__()

        self.esm_proj = nn.Sequential(
            nn.Linear(esm_dim, 512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512, 256)
        )

        self.mol_proj = nn.Sequential(
            nn.Linear(mol_dim, 512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512, 256)
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=256,
            nhead=8,
            dim_feedforward=512,
            dropout=dropout,
            batch_first=True
        )

        self.esm_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=2,
            enable_nested_tensor=False
        )

        self.sm_proj = nn.Sequential(
            nn.Linear(1, 64),
            nn.ReLU(),
            nn.Linear(64, 128),
            nn.LayerNorm(128)
        )

        self.enz_proj = nn.Sequential(
            nn.Linear(1, 64),
            nn.ReLU(),
            nn.Linear(64, 128),
            nn.LayerNorm(128)
        )

        self.fc1 = nn.Linear(768, hidden_dim)
        self.bn1 = nn.BatchNorm1d(hidden_dim)

        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.bn2 = nn.BatchNorm1d(hidden_dim)

        self.fc3 = nn.Linear(hidden_dim, hidden_dim // 2)
        self.bn3 = nn.BatchNorm1d(hidden_dim // 2)

        self.fc4 = nn.Linear(hidden_dim // 2, 1)
        self.dropout = nn.Dropout(0.2)

    def forward(self, esm_feat, esm_mask, mol_feat, sm_load, enz_load):

        esm_feat = self.esm_proj(esm_feat)

        src_mask = (esm_mask == 0)

        esm_feat = self.esm_encoder(
            esm_feat,
            src_key_padding_mask=src_mask
        )

        mask_expanded = esm_mask.unsqueeze(-1).float()
        denom = mask_expanded.sum(dim=1) + 1e-8

        esm_pooled = (
            esm_feat * mask_expanded
        ).sum(dim=1) / denom

        mol_proj = self.mol_proj(mol_feat)
        sm_proj = self.sm_proj(sm_load)
        enz_proj = self.enz_proj(enz_load)

        x = torch.cat(
            [esm_pooled, enz_proj, mol_proj, sm_proj],
            dim=-1
        )

        x = F.relu(self.bn1(self.fc1(x)))

        residual = x
        x = F.relu(self.bn2(self.fc2(x)))
        x = self.dropout(x)
        x = x + residual

        x = F.relu(self.bn3(self.fc3(x)))
        x = self.fc4(x)

        return x.squeeze(-1)


# ============================================================
# 3. 推理数据集
# ============================================================

class CandidateDataset(Dataset):

    def __init__(self, df, esm_dict, mol_dict, scaler):

        self.df = df.reset_index(drop=True)
        self.esm_dict = esm_dict
        self.mol_dict = mol_dict
        self.scaler = scaler

        # 必须沿用训练时的处理：clip(lower=0) -> log1p -> 训练集均值方差标准化
        sm_raw = pd.to_numeric(
            self.df[SM_LOADING_COL], errors="coerce"
        ).fillna(0).clip(lower=0).values.astype(np.float64)

        enz_raw = pd.to_numeric(
            self.df[ENZ_LOADING_COL], errors="coerce"
        ).fillna(0).clip(lower=0).values.astype(np.float64)

        sm_log = np.log1p(sm_raw)
        enz_log = np.log1p(enz_raw)

        self.sm_norm = (
            (sm_log - float(scaler["sm_mean"])) /
            float(scaler["sm_std"])
        ).astype(np.float32)

        self.enz_norm = (
            (enz_log - float(scaler["enz_mean"])) /
            float(scaler["enz_std"])
        ).astype(np.float32)

        self.names = self.df[NAME_COL].astype(str).tolist()
        self.smiles = self.df[SM_COL].astype(str).tolist()

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):

        name = self.names[i]
        smiles = self.smiles[i]

        esm_data = self.esm_dict[name]

        esm_emb = torch.as_tensor(
            esm_data["emb"], dtype=torch.float32
        )
        esm_mask = torch.as_tensor(
            esm_data["mask"], dtype=torch.long
        )

        L = min(esm_emb.shape[0], esm_mask.shape[0])
        esm_emb = esm_emb[:L]
        esm_mask = esm_mask[:L]

        mol_feat = torch.as_tensor(
            self.mol_dict[smiles], dtype=torch.float32
        ).reshape(-1)

        if esm_emb.ndim != 2 or esm_emb.shape[1] != 1280:
            raise ValueError(
                f"酶 {name} 的 ESM 特征维度错误：{tuple(esm_emb.shape)}，应为 (L,1280)"
            )

        if mol_feat.numel() != 768:
            raise ValueError(
                f"底物 {smiles} 的 MolFormer 特征维度错误：{tuple(mol_feat.shape)}，应为 768"
            )

        return (
            esm_emb,
            esm_mask,
            mol_feat,
            torch.tensor([self.sm_norm[i]], dtype=torch.float32),
            torch.tensor([self.enz_norm[i]], dtype=torch.float32),
            name,
            smiles,
            i
        )


def collate_fn(batch):

    max_len = max(x[0].shape[0] for x in batch)

    embs, masks = [], []

    for x in batch:
        emb, mask = x[0], x[1]
        L = min(emb.shape[0], mask.shape[0])
        emb, mask = emb[:L], mask[:L]

        pad_len = max_len - L
        if pad_len > 0:
            emb = torch.cat(
                [emb, torch.zeros(pad_len, emb.shape[1], dtype=emb.dtype)],
                dim=0
            )
            mask = torch.cat(
                [mask, torch.zeros(pad_len, dtype=mask.dtype)],
                dim=0
            )

        embs.append(emb)
        masks.append(mask)

    return (
        torch.stack(embs),
        torch.stack(masks),
        torch.stack([x[2] for x in batch]),
        torch.stack([x[3] for x in batch]),
        torch.stack([x[4] for x in batch]),
        [x[5] for x in batch],
        [x[6] for x in batch],
        [x[7] for x in batch]
    )


# ============================================================
# 4. 加载模型权重
# ============================================================

def load_model(device):

    model = EnzymeSubstrateRegressor().to(device)

    checkpoint = torch.load(MODEL_PATH, map_location=device)

    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        checkpoint = checkpoint["state_dict"]

    checkpoint = {
        k.replace("module.", ""): v
        for k, v in checkpoint.items()
    }

    # 推理时直接加载微调后的完整回归权重。
    # 不要调用训练脚本中的 load_pretrained()，也不要重新初始化 fc4。
    model.load_state_dict(checkpoint, strict=True)

    model.eval()
    return model


# ============================================================
# 5. 主程序
# ============================================================

def main():

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    for path in [INPUT_CSV, ESM_PKL, MOL_PKL, MODEL_PATH, SCALER_PATH]:
        if not os.path.exists(path):
            raise FileNotFoundError(f"文件不存在：{path}")

    # 读取候选组合
    df = pd.read_csv(INPUT_CSV)

    required_cols = [
        NAME_COL, SM_COL, SM_LOADING_COL, ENZ_LOADING_COL
    ]
    missing_cols = [c for c in required_cols if c not in df.columns]
    if missing_cols:
        raise ValueError(f"输入 CSV 缺少列：{missing_cols}")

    df = df.copy()
    df[NAME_COL] = df[NAME_COL].astype(str).str.strip()
    df[SM_COL] = df[SM_COL].astype(str).str.strip()

    if df[required_cols].isnull().any().any():
        raise ValueError("输入 CSV 四列中存在空值，请先检查。")

    # 读取预先提取好的特征
    with open(ESM_PKL, "rb") as f:
        esm_dict = pickle.load(f)

    with open(MOL_PKL, "rb") as f:
        mol_dict = pickle.load(f)

    with open(SCALER_PATH, "r", encoding="utf-8") as f:
        scaler = json.load(f)

    print("候选组合数:", len(df))
    print("ESM 特征条目数:", len(esm_dict))
    print("MolFormer 特征条目数:", len(mol_dict))

    # 检查所有候选酶和底物是否都有特征
    missing_enzymes = sorted(set(df[NAME_COL]) - set(esm_dict.keys()))
    missing_smiles = sorted(set(df[SM_COL]) - set(mol_dict.keys()))

    if missing_enzymes or missing_smiles:
        print("\n特征缺失检查未通过：")
        if missing_enzymes:
            print("缺少 ESM 特征的酶数量:", len(missing_enzymes))
            print("示例:", missing_enzymes[:20])
        if missing_smiles:
            print("缺少 MolFormer 特征的底物数量:", len(missing_smiles))
            print("示例:", missing_smiles[:20])
        raise KeyError(
            "候选 CSV 中存在未提取特征的酶或底物。请补齐 PKL 后再运行。"
        )

    print("ESM2 / MolFormer 特征覆盖检查通过。")

    # 检查浓度数值
    for col in [SM_LOADING_COL, ENZ_LOADING_COL]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        if df[col].isna().any():
            raise ValueError(f"{col} 存在无法转换为数字的值。")

    dataset = CandidateDataset(df, esm_dict, mol_dict, scaler)

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(device.type == "cuda"),
        collate_fn=collate_fn,
        drop_last=False
    )

    model = load_model(device)

    all_pred_z = []
    all_names = []
    all_smiles = []
    all_indices = []

    with torch.no_grad():

        for batch in loader:

            (
                esm_feat,
                esm_mask,
                mol_feat,
                sm_load,
                enz_load,
                names,
                smiles,
                indices
            ) = batch

            esm_feat = esm_feat.to(device, non_blocking=True)
            esm_mask = esm_mask.to(device, non_blocking=True)
            mol_feat = mol_feat.to(device, non_blocking=True)
            sm_load = sm_load.to(device, non_blocking=True)
            enz_load = enz_load.to(device, non_blocking=True)

            pred_z = model(
                esm_feat,
                esm_mask,
                mol_feat,
                sm_load,
                enz_load
            )

            all_pred_z.extend(pred_z.cpu().numpy().tolist())
            all_names.extend(names)
            all_smiles.extend(smiles)
            all_indices.extend(indices)

    # 反标准化：z-score -> log1p -> 原始 Activity 单位
    pred_z = np.asarray(all_pred_z, dtype=np.float64)

    pred_activity = np.expm1(
        pred_z * float(scaler["activity_std"]) +
        float(scaler["activity_mean"])
    )

    result = df.copy()
    result["Pred_Activity"] = pred_activity

    # 同一底物内部排名：只在相同 SMILES 之间比较酶
    result["Pred_Rank_in_SM"] = (
        result.groupby(SM_COL)["Pred_Activity"]
        .rank(ascending=False, method="min")
        .astype(int)
    )

    result = result.sort_values(
        [SM_COL, "Pred_Rank_in_SM", "Pred_Activity"],
        ascending=[True, True, False]
    )

    all_path = os.path.join(OUTPUT_DIR, "all_candidate_predictions.csv")
    result.to_csv(all_path, index=False, encoding="utf-8-sig")

    # 额外导出全体组合预测值最高的 100 条，供初筛参考。
    # 注意：跨不同底物的全局比较需结合实验目的判断；同一底物内排名更直接。
    top100 = result.sort_values(
        "Pred_Activity", ascending=False
    ).head(100)

    top100_path = os.path.join(OUTPUT_DIR, "Top100_predicted_activity.csv")
    top100.to_csv(top100_path, index=False, encoding="utf-8-sig")

    print("\n预测完成！")
    print("全部预测结果:", all_path)
    print("Top100 结果:", top100_path)
    print("\n预测值描述统计：")
    print(result["Pred_Activity"].describe())
    print("\nTop 10:")
    print(top100.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
