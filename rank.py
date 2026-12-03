# -*- coding: utf-8 -*-

import os
import pickle
import numpy as np
import pandas as pd

import torch
import torch.nn as nn

########################################
# 路径
########################################

MODEL_DIR = "/data/caoying/softwares/酶R2/enzyme_交接20260609/微调/KRD/13K/重新训练/model_浓度/权重为2.5_16_64/model_Activity_regression_v2"

MODEL_PATH = os.path.join(MODEL_DIR, "best_model.pth")

NORM_PATH = os.path.join(
    MODEL_DIR,
    "concentration_normalization.pkl"
)

ESM_PKL = "/data/caoying/softwares/酶R2/enzyme_交接20260609/微调/测试/data/ESM_10000.pkl"

MOL_PKL = "/data/caoying/softwares/酶R2/enzyme_交接20260609/微调/测试/data/96SM_std.pkl"

INPUT_CSV = "/data/caoying/softwares/酶R2/enzyme_交接20260609/微调/测试/data/10000X96_std.csv"

OUTPUT_CSV = os.path.join(MODEL_DIR, "10000X_96SM_std.csv")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

########################################
# 列名
########################################

ENZYME_COL = "Name"
SMILES_COL = "SM"

########################################
# Model
########################################

class ActivityRegressor(nn.Module):

    def __init__(self, esm_dim=1280, mol_dim=768, dropout=0.2):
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
            # nn.Linear(1, 16),
            # nn.GELU(),
            # nn.Linear(16, 16),
            nn.Linear(1, 64),
            nn.GELU(),
            nn.Linear(64, 64),
            nn.GELU()
        )

        self.enz_proj = nn.Sequential(
            nn.Linear(1, 64),
            nn.GELU(),
            nn.Linear(64, 64),
            # nn.Linear(1, 16),
            # nn.GELU(),
            # nn.Linear(16, 16),
            nn.GELU()
        )

        self.fusion = nn.Sequential(
            #nn.Linear(1056, 256),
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

    def forward(self,
                esm_emb,
                esm_mask,
                mol_feat,
                sm_conc,
                enz_conc):

        esm_token = self.esm_proj(esm_emb)

        mask = esm_mask.unsqueeze(-1).float()

        esm_pool = (
            esm_token * mask
        ).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)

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

# class ActivityRegressor(nn.Module):
#     def __init__(self, esm_dim=1280, mol_dim=768, dropout=0.1, hidden_dim=256):
#         super().__init__()
#         self.esm_proj = nn.Sequential(nn.Linear(esm_dim, 512), nn.ReLU(), nn.Dropout(dropout), nn.Linear(512, 256))
#         self.mol_proj = nn.Sequential(nn.Linear(mol_dim, 512), nn.ReLU(), nn.Dropout(dropout), nn.Linear(512, 256))
#         layer = nn.TransformerEncoderLayer(d_model=256, nhead=8, dim_feedforward=512, dropout=dropout, batch_first=True)
#         self.esm_encoder = nn.TransformerEncoder(layer, num_layers=2, enable_nested_tensor=False)
#         # 浓度分支降维：1 -> 64 -> 64（原为 128），微调集浓度域偏移大、组内信号弱，降低其表达容量
#         self.sm_proj = nn.Sequential(nn.Linear(1, 64), nn.ReLU(), nn.Linear(64, 64), nn.LayerNorm(64))
#         self.enz_proj = nn.Sequential(nn.Linear(1, 64), nn.ReLU(), nn.Linear(64, 64), nn.LayerNorm(64))
#         #256(esm_pooled) + 64(enz) + 256(mol) + 64(sm) = 640
#         self.fc1, self.bn1 = nn.Linear(640, hidden_dim), nn.BatchNorm1d(hidden_dim)
#         self.fc2, self.bn2 = nn.Linear(hidden_dim, hidden_dim), nn.BatchNorm1d(hidden_dim)
#         self.fc3, self.bn3 = nn.Linear(hidden_dim, hidden_dim // 2), nn.BatchNorm1d(hidden_dim // 2)
#         self.fc4, self.dropout = nn.Linear(hidden_dim // 2, 1), nn.Dropout(0.2)

#     def forward(self, esm, mask, mol, sm, enz):
#         x = self.esm_proj(esm)
#         x = self.esm_encoder(x, src_key_padding_mask=~mask)
#         m = mask.unsqueeze(-1).float()
#         pooled = (x * m).sum(1) / m.sum(1).clamp_min(1e-8)
#         x = torch.cat([pooled, self.enz_proj(enz), self.mol_proj(mol), self.sm_proj(sm)], dim=-1)
#         x = F.relu(self.bn1(self.fc1(x)))
#         residual = x
#         x = self.dropout(F.relu(self.bn2(self.fc2(x)))) + residual
#         x = F.relu(self.bn3(self.fc3(x)))
#         return self.fc4(x).squeeze(-1)



########################################
# 数据处理
########################################

def concentration_to_molar(values, unit):

    factors = {
        "M":1.0,
        "mM":1e-3,
        "uM":1e-6,
        "μM":1e-6,
        "nM":1e-9
    }

    return values.astype(float) * factors[unit]


def get_esm_item(esm_dict, name):

    item = esm_dict[str(name)]

    if isinstance(item, dict):
        emb = item.get(
            "emb",
            item.get(
                "embedding",
                item.get("features")
            )
        )

        mask = item.get("mask")

    else:
        emb = item
        mask = None

    emb = torch.tensor(
        emb,
        dtype=torch.float32
    )

    if mask is None:
        mask = torch.ones(
            emb.shape[0],
            dtype=torch.bool
        )
    else:
        mask = torch.tensor(mask).bool()

    return emb, mask


def get_mol_item(mol_dict, sm):

    item = mol_dict[str(sm)]

    if isinstance(item, dict):
        item = item.get(
            "emb",
            item.get(
                "embedding",
                item.get("features")
            )
        )

    return torch.tensor(
        item,
        dtype=torch.float32
    ).reshape(-1)

########################################
# 主程序
########################################

print("Loading model...")

with open(NORM_PATH, "rb") as f:
    norm_info = pickle.load(f)

with open(ESM_PKL, "rb") as f:
    esm_dict = pickle.load(f)

with open(MOL_PKL, "rb") as f:
    mol_dict = pickle.load(f)

df = pd.read_csv(INPUT_CSV)

SM_COL = norm_info["SM_COL"]
ENZ_COL = norm_info["ENZ_COL"]

SM_UNIT = norm_info["SM_UNIT"]
ENZ_UNIT = norm_info["ENZ_UNIT"]

########################################
# 浓度归一化
########################################

df["_SM_M"] = concentration_to_molar(
    df[SM_COL],
    SM_UNIT
)

df["_ENZ_M"] = concentration_to_molar(
    df[ENZ_COL],
    ENZ_UNIT
)

df["_SM_LOG"] = np.log10(
    df["_SM_M"].clip(lower=1e-15)
)

df["_ENZ_LOG"] = np.log10(
    df["_ENZ_M"].clip(lower=1e-15)
)

df["SM_norm"] = (
    df["_SM_LOG"]
    - norm_info["SM_LOG10_M_MEAN"]
) / norm_info["SM_LOG10_M_STD"]

df["ENZ_norm"] = (
    df["_ENZ_LOG"]
    - norm_info["ENZ_LOG10_M_MEAN"]
) / norm_info["ENZ_LOG10_M_STD"]

########################################
# 自动识别维度
########################################

sample_esm, _ = get_esm_item(
    esm_dict,
    df.iloc[0][ENZYME_COL]
)

sample_mol = get_mol_item(
    mol_dict,
    df.iloc[0][SMILES_COL]
)

model = ActivityRegressor(
    esm_dim=sample_esm.shape[1],
    mol_dim=sample_mol.shape[0]
).to(DEVICE)

ckpt = torch.load(
    MODEL_PATH,
    map_location=DEVICE
)

model.load_state_dict(
    ckpt["model_state_dict"]
)

model.eval()

########################################
# 推理
########################################

preds = []

with torch.no_grad():

    for _, row in df.iterrows():

        esm_emb, esm_mask = get_esm_item(
            esm_dict,
            row[ENZYME_COL]
        )

        mol_feat = get_mol_item(
            mol_dict,
            row[SMILES_COL]
        )

        esm_emb = esm_emb.unsqueeze(0).to(DEVICE)
        esm_mask = esm_mask.unsqueeze(0).to(DEVICE)

        mol_feat = mol_feat.unsqueeze(0).to(DEVICE)

        sm = torch.tensor(
            [[row["SM_norm"]]],
            dtype=torch.float32
        ).to(DEVICE)

        enz = torch.tensor(
            [[row["ENZ_norm"]]],
            dtype=torch.float32
        ).to(DEVICE)

        pred_log = model(
            esm_emb,
            esm_mask,
            mol_feat,
            sm,
            enz
        )

        pred_activity = np.expm1(
            pred_log.cpu().numpy()[0]

        # 不再 clip 负值，保留排序信息
        # pred_activity = max(
        #     pred_activity,
        #     0.0
        )

        preds.append(pred_activity)
        
# df["Activity_pred"] = preds
df["Pred_Activity"] = preds


df.to_csv(
    OUTPUT_CSV,
    index=False
)

print("Done.")
print("Output:", OUTPUT_CSV)
