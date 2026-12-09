
# -*- coding: utf-8 -*-
"""
Activity 三分类训练
- ESM2: emb.npy + mask.npy + names.json
- MolFormer: PKL
- 双浓度分支：酶浓度(nM) + 底物浓度(mM)
- 按底物互斥划分：train.txt / val.txt / test.txt
- Class 0: Activity < 0.03
- Class 1: 0.03 <= Activity < 0.15
- Class 2: 0.15 <= Activity <= 10
"""

import os, json, pickle, random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score,
    precision_score, recall_score, roc_auc_score,
    average_precision_score, confusion_matrix,
    classification_report
)

# ============================================================
# 1. 路径和参数：运行前检查
# ============================================================

BASE_DIR = "/data/caoying/softwares/酶R2/enzyme_交接20260609/微调/KRD/31k"

CSV_PATH = os.path.join(
    BASE_DIR, "split_data_按底物划分",
    "KRD_SC互斥_计算分子量_std.csv"
)

ESM_DIR = os.path.join(BASE_DIR, "ESM_31k_memmap")
MOL_PKL = os.path.join(BASE_DIR, "SM_31krd.pkl")

SPLIT_DIR = os.path.join(BASE_DIR, "split_data_按底物划分")
TRAIN_TXT = os.path.join(SPLIT_DIR, "train.txt")
VAL_TXT = os.path.join(SPLIT_DIR, "val.txt")
TEST_TXT = os.path.join(SPLIT_DIR, "test.txt")

OUT_DIR = os.path.join(BASE_DIR, "Activity_3class_按底物互斥_双浓度")
os.makedirs(OUT_DIR, exist_ok=True)

# CSV列名
ID_COL = "idx"
ENZYME_COL = "Name"
SMILES_COL = "SM"
LABEL_COL = "Activity"

ENZ_COL = "Enzyme Loading(nM)"
SM_COL = "SM Loading(mM)"

# 浓度单位
ENZ_UNIT = "nM"
SM_UNIT = "mM"

# 随机种子和训练参数
SEED = 123
BATCH_SIZE = 64
NUM_WORKERS = 4
EPOCHS = 200
LR = 1e-6
WEIGHT_DECAY = 1e-3
DROPOUT = 0.30
PATIENCE = 25
MIN_DELTA = 1e-4
GRAD_CLIP = 1.0

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 类别权重自动计算；如果想固定权重，可将 AUTO_CLASS_WEIGHT=False
AUTO_CLASS_WEIGHT = True
FIXED_CLASS_WEIGHTS = [1.0, 1.5, 2.0]

# ============================================================
# 2. 随机种子
# ============================================================

def seed_everything(seed=123):
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


seed_everything(SEED)


# ============================================================
# 3. Activity 转三分类标签
# ============================================================

def activity_to_class(x):
    x = float(x)

    if not np.isfinite(x) or x < 0:
        raise ValueError(f"Activity存在负值或非法值: {x}")

    if x > 10:
        raise ValueError(
            f"发现Activity大于10的样本: {x}。"
            "当前定义Class 2范围为[0.15,10]，请先处理这些样本。"
        )

    if x < 0.03:
        return 0
    elif x < 0.15:
        return 1
    else:
        return 2


# ============================================================
# 4. 浓度单位转换
# ============================================================

UNIT_TO_MOLAR = {
    "M": 1.0,
    "mM": 1e-3,
    "uM": 1e-6,
    "μM": 1e-6,
    "nM": 1e-9,
    "pM": 1e-12
}


def concentration_to_log_molar(values, unit, name):
    if unit not in UNIT_TO_MOLAR:
        raise ValueError(f"{name}浓度单位不支持: {unit}")

    values = np.asarray(values, dtype=np.float64)

    if not np.isfinite(values).all():
        raise ValueError(f"{name}浓度存在NaN或Inf")

    if (values <= 0).any():
        raise ValueError(f"{name}浓度必须大于0，请检查数据")

    molar = values * UNIT_TO_MOLAR[unit]
    return np.log10(molar)


# ============================================================
# 5. 读取划分文件
# ============================================================

def read_ids(path):
    if not os.path.isfile(path):
        raise FileNotFoundError(f"划分文件不存在: {path}")

    ids = set()

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            x = line.strip().split(",")[0].strip()
            if x and x.lower() not in {"idx", "id"}:
                ids.add(x)

    return ids


# ============================================================
# 6. 数据读取和底物互斥检查
# ============================================================

def load_data():
    df = pd.read_csv(CSV_PATH)

    required = [
        ID_COL, ENZYME_COL, SMILES_COL,
        LABEL_COL, ENZ_COL, SM_COL
    ]

    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"CSV缺少列: {missing}")

    df = df.dropna(subset=required).copy()

    for c in [ID_COL, ENZYME_COL, SMILES_COL]:
        df[c] = df[c].astype(str).str.strip()

    for c in [LABEL_COL, ENZ_COL, SM_COL]:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df = df.dropna(subset=[LABEL_COL, ENZ_COL, SM_COL]).copy()

    if df[ID_COL].duplicated().any():
        raise ValueError("CSV的idx存在重复，请检查数据。")

    # 标签转换
    df["class"] = df[LABEL_COL].apply(activity_to_class).astype(int)

    # 浓度转换为log10(M)
    df["enz_logM"] = concentration_to_log_molar(
        df[ENZ_COL], ENZ_UNIT, "酶"
    )
    df["sm_logM"] = concentration_to_log_molar(
        df[SM_COL], SM_UNIT, "底物"
    )

    df = df.reset_index(drop=True)

    train_ids = read_ids(TRAIN_TXT)
    val_ids = read_ids(VAL_TXT)
    test_ids = read_ids(TEST_TXT)

    # 检查idx交集
    if train_ids & val_ids:
        raise ValueError("Train和Val的idx存在交集")
    if train_ids & test_ids:
        raise ValueError("Train和Test的idx存在交集")
    if val_ids & test_ids:
        raise ValueError("Val和Test的idx存在交集")

    idx_map = dict(zip(df[ID_COL], df.index))

    def select(ids, name):
        unknown = ids - set(idx_map)

        if unknown:
            raise ValueError(
                f"{name}存在无法匹配CSV的idx，例如: {list(unknown)[:5]}"
            )

        out = df.iloc[
            [idx_map[x] for x in ids]
        ].copy().reset_index(drop=True)

        if len(out) == 0:
            raise ValueError(f"{name}数据集为空")

        return out

    train_df = select(train_ids, "Train")
    val_df = select(val_ids, "Val")
    test_df = select(test_ids, "Test")

    # 使用RDKit规范化SMILES，检查真正的底物结构是否交叉
    try:
        from rdkit import Chem

        def substrate_key(s):
            mol = Chem.MolFromSmiles(str(s).strip())
            if mol is None:
                raise ValueError(f"无效SMILES: {s}")
            return Chem.MolToSmiles(
                mol, canonical=True, isomericSmiles=True
            )

    except ImportError:
        print("警告：未安装RDKit，使用原始SMILES检查底物交集。")

        def substrate_key(s):
            return str(s).strip()

    tr_sm = set(train_df[SMILES_COL].map(substrate_key))
    va_sm = set(val_df[SMILES_COL].map(substrate_key))
    te_sm = set(test_df[SMILES_COL].map(substrate_key))

    if tr_sm & va_sm:
        raise ValueError("训练集和验证集存在相同底物！")
    if tr_sm & te_sm:
        raise ValueError("训练集和测试集存在相同底物！")
    if va_sm & te_sm:
        raise ValueError("验证集和测试集存在相同底物！")

    print("\n========== 底物互斥检查通过 ==========")
    print(f"Train底物数: {len(tr_sm)}")
    print(f"Val底物数: {len(va_sm)}")
    print(f"Test底物数: {len(te_sm)}")

    # 酶允许跨集合
    print("重复酶数量:")
    print("Train-Val:", len(set(train_df[ENZYME_COL]) & set(val_df[ENZYME_COL])))
    print("Train-Test:", len(set(train_df[ENZYME_COL]) & set(test_df[ENZYME_COL])))
    print("Val-Test:", len(set(val_df[ENZYME_COL]) & set(test_df[ENZYME_COL])))

    total = len(train_df) + len(val_df) + len(test_df)

    print("\n========== 数据集划分 ==========")
    for name, part in [
        ("Train", train_df),
        ("Val", val_df),
        ("Test", test_df)
    ]:
        print(f"\n{name}: {len(part)}条")
        print(f"样本占比: {len(part) / total:.2%}")
        print(f"酶数量: {part[ENZYME_COL].nunique()}")
        print(f"底物数量: {part[SMILES_COL].nunique()}")
        print(
            "类别数量:",
            part["class"].value_counts()
            .reindex([0, 1, 2], fill_value=0).to_dict()
        )
        print(
            "类别比例:",
            (part["class"].value_counts(normalize=True)
             .reindex([0, 1, 2], fill_value=0) * 100).round(2).to_dict()
        )

    print("\n注意：按底物分组时，样本比例可能略偏离精确8:1:1。")

    return train_df, val_df, test_df


# ============================================================
# 7. 仅使用训练集计算浓度标准化参数
# ============================================================

def get_conc_stats(train_df):
    enz_mean = float(train_df["enz_logM"].mean())
    enz_std = float(train_df["enz_logM"].std())

    sm_mean = float(train_df["sm_logM"].mean())
    sm_std = float(train_df["sm_logM"].std())

    enz_std = enz_std if np.isfinite(enz_std) and enz_std > 1e-8 else 1.0
    sm_std = sm_std if np.isfinite(sm_std) and sm_std > 1e-8 else 1.0

    stats = {
        "enz_mean": enz_mean,
        "enz_std": enz_std,
        "sm_mean": sm_mean,
        "sm_std": sm_std,
        "enz_unit": ENZ_UNIT,
        "sm_unit": SM_UNIT
    }

    with open(
        os.path.join(OUT_DIR, "concentration_stats.json"),
        "w", encoding="utf-8"
    ) as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    print("\n浓度标准化参数（仅训练集）:")
    print(f"Enzyme log10(M): {enz_mean:.6f} ± {enz_std:.6f}")
    print(f"Substrate log10(M): {sm_mean:.6f} ± {sm_std:.6f}")

    return stats


# ============================================================
# 8. ESM2 memmap读取
# ============================================================

def load_esm():
    emb_path = os.path.join(ESM_DIR, "emb.npy")
    mask_path = os.path.join(ESM_DIR, "mask.npy")
    names_path = os.path.join(ESM_DIR, "names.json")

    for p in [emb_path, mask_path, names_path]:
        if not os.path.isfile(p):
            raise FileNotFoundError(f"ESM文件不存在: {p}")

    emb = np.load(emb_path, mmap_mode="r")
    mask = np.load(mask_path, mmap_mode="r")

    with open(names_path, "r", encoding="utf-8") as f:
        names = json.load(f)

    if emb.ndim != 3 or emb.shape[1:] != (400, 1280):
        raise ValueError(f"ESM emb形状错误: {emb.shape}")

    if mask.shape != emb.shape[:2] or len(names) != len(emb):
        raise ValueError("ESM emb、mask、names数量或形状不匹配")

    name_map = {}

    for i, name in enumerate(names):
        key = str(name).strip()
        if key in name_map:
            raise ValueError(f"ESM names.json存在重复酶名称: {key}")
        name_map[key] = i

    print("\nESM2特征:", emb.shape)
    print("ESM2 mask:", mask.shape)

    return emb, mask, name_map


# ============================================================
# 9. MolFormer读取
# ============================================================

def load_mol():
    if not os.path.isfile(MOL_PKL):
        raise FileNotFoundError(MOL_PKL)

    with open(MOL_PKL, "rb") as f:
        data = pickle.load(f)

    if not isinstance(data, dict):
        raise TypeError("MolFormer PKL必须是以SMILES为键的dict")

    def extract(v):
        if isinstance(v, dict):
            for k in ["emb", "embedding", "features"]:
                if k in v:
                    v = v[k]
                    break
            else:
                raise ValueError(
                    "MolFormer特征字典中没有emb/embedding/features"
                )

        arr = np.asarray(v, dtype=np.float32).reshape(-1)

        if not np.isfinite(arr).all():
            raise ValueError("MolFormer特征包含NaN或Inf")

        return arr

    mol_map = {
        str(k).strip(): extract(v)
        for k, v in data.items()
    }

    dims = {len(v) for v in mol_map.values()}

    if len(dims) != 1:
        raise ValueError(f"MolFormer特征维度不一致: {dims}")

    mol_dim = dims.pop()

    print(f"MolFormer特征: {len(mol_map)}条，维度={mol_dim}")

    return mol_map, mol_dim


# ============================================================
# 10. Dataset
# ============================================================

class ActivityDataset(Dataset):
    def __init__(
        self, df, esm, esm_mask, name_map,
        mol_map, stats
    ):
        self.df = df.reset_index(drop=True)
        self.esm = esm
        self.esm_mask = esm_mask
        self.name_map = name_map
        self.stats = stats

        missing_esm = set(self.df[ENZYME_COL]) - set(name_map)
        missing_mol = set(self.df[SMILES_COL]) - set(mol_map)

        if missing_esm:
            raise ValueError(f"ESM缺少酶特征: {list(missing_esm)[:5]}")

        if missing_mol:
            raise ValueError(f"MolFormer缺少底物特征: {list(missing_mol)[:5]}")

        self.esm_ids = self.df[ENZYME_COL].map(name_map).to_numpy()
        self.mol_features = [
            mol_map[s] for s in self.df[SMILES_COL]
        ]

        self.enz = self.df["enz_logM"].to_numpy(np.float32)
        self.sm = self.df["sm_logM"].to_numpy(np.float32)
        self.labels = self.df["class"].to_numpy(np.int64)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        eid = self.esm_ids[idx]

        esm = np.array(
            self.esm[eid], dtype=np.float32, copy=True
        )
        mask = np.array(
            self.esm_mask[eid], dtype=np.uint8, copy=True
        )

        enz = (
            self.enz[idx] - self.stats["enz_mean"]
        ) / self.stats["enz_std"]

        sm = (
            self.sm[idx] - self.stats["sm_mean"]
        ) / self.stats["sm_std"]

        mol = self.mol_features[idx]

        return (
            torch.from_numpy(esm),
            torch.from_numpy(mask.astype(bool)),
            torch.from_numpy(mol.copy()),
            torch.tensor([sm], dtype=torch.float32),
            torch.tensor([enz], dtype=torch.float32),
            torch.tensor(self.labels[idx], dtype=torch.long)
        )


# ============================================================
# 11. ESM2和MolFormer交互融合
# ============================================================

class CrossFusion(nn.Module):
    def __init__(self, dim=256, dropout=0.30):
        super().__init__()

        self.gate = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.Sigmoid()
        )

        self.interaction = nn.Sequential(
            nn.Linear(dim * 4, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.GELU()
        )

    def forward(self, e, m):
        gate = self.gate(torch.cat([e, m], dim=-1))

        e1 = e * gate
        m1 = m * (1.0 - gate)

        x = torch.cat([
            e1,
            m1,
            e1 * m1,
            torch.abs(e1 - m1)
        ], dim=-1)

        return self.interaction(x)


# ============================================================
# 12. 双浓度三分类模型
# ============================================================

class ActivityClassifierDualConc(nn.Module):
    def __init__(self, esm_dim=1280, mol_dim=768, dropout=0.30):
        super().__init__()

        # ESM2
        self.esm_proj = nn.Sequential(
            nn.Linear(esm_dim, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.GELU()
        )

        # MolFormer
        self.mol_proj = nn.Sequential(
            nn.Linear(mol_dim, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.GELU()
        )

        # ESM2-MolFormer交互融合
        self.cross_fusion = CrossFusion(256, dropout)

        # 酶浓度独立分支
        self.enz_proj = nn.Sequential(
            nn.Linear(1, 16),
            nn.LayerNorm(16),
            nn.GELU(),
            nn.Linear(16, 32),
            nn.LayerNorm(32),
            nn.GELU()
        )

        # 底物浓度独立分支
        self.sm_proj = nn.Sequential(
            nn.Linear(1, 16),
            nn.LayerNorm(16),
            nn.GELU(),
            nn.Linear(16, 32),
            nn.LayerNorm(32),
            nn.GELU()
        )

        # 酶浓度与底物浓度交互
        self.conc_interaction = nn.Sequential(
            nn.Linear(32 * 3, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.LayerNorm(32),
            nn.GELU()
        )

        # 256 + 32 + 32 + 32 = 352
        self.fc1 = nn.Linear(352, 256)
        self.norm1 = nn.LayerNorm(256)

        self.fc2 = nn.Linear(256, 256)
        self.norm2 = nn.LayerNorm(256)

        self.fc3 = nn.Linear(256, 128)
        self.norm3 = nn.LayerNorm(128)

        self.dropout = nn.Dropout(dropout)

        # 三分类输出
        self.out = nn.Linear(128, 3)

    def forward(self, esm, mask, mol, sm, enz):
        # ESM2 masked mean pooling
        mf = mask.unsqueeze(-1).to(esm.dtype)

        pooled = (
            (esm * mf).sum(dim=1)
            / mf.sum(dim=1).clamp_min(1.0)
        )

        e = self.esm_proj(pooled)
        m = self.mol_proj(mol)

        # 蛋白质与底物融合
        bio_feat = self.cross_fusion(e, m)

        # 两个独立浓度分支
        enz_feat = self.enz_proj(enz)
        sm_feat = self.sm_proj(sm)

        # 浓度交互特征
        conc_feat = torch.cat([
            enz_feat,
            sm_feat,
            enz_feat * sm_feat
        ], dim=-1)

        conc_interaction = self.conc_interaction(conc_feat)

        # 四路特征融合
        x = torch.cat([
            bio_feat,
            enz_feat,
            sm_feat,
            conc_interaction
        ], dim=-1)

        x = F.gelu(self.norm1(self.fc1(x)))

        residual = x
        x = self.dropout(F.gelu(self.norm2(self.fc2(x)))) + residual

        x = self.dropout(F.gelu(self.norm3(self.fc3(x))))

        return self.out(x)


# ============================================================
# 13. 评价指标
# ============================================================

def safe_auc_ap(y_binary, score):
    if len(np.unique(y_binary)) < 2:
        return np.nan, np.nan

    auc = roc_auc_score(y_binary, score)
    ap = average_precision_score(y_binary, score)

    return float(auc), float(ap)


def calculate_metrics(y, probs):
    pred = probs.argmax(axis=1)

    result = {
        "accuracy": accuracy_score(y, pred),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "macro_f1": f1_score(
            y, pred, average="macro", zero_division=0
        ),
        "weighted_f1": f1_score(
            y, pred, average="weighted", zero_division=0
        ),
        "macro_precision": precision_score(
            y, pred, average="macro", zero_division=0
        ),
        "macro_recall": recall_score(
            y, pred, average="macro", zero_division=0
        )
    }

    for c in range(3):
        result[f"class{c}_precision"] = precision_score(
            y, pred, labels=[c], average="macro", zero_division=0
        )
        result[f"class{c}_recall"] = recall_score(
            y, pred, labels=[c], average="macro", zero_division=0
        )
        result[f"class{c}_f1"] = f1_score(
            y, pred, labels=[c], average="macro", zero_division=0
        )

        auc, ap = safe_auc_ap(
            (y == c).astype(int),
            probs[:, c]
        )

        result[f"class{c}_auc"] = auc
        result[f"class{c}_ap"] = ap

    # 中高活性Class 2作为主要筛选目标
    result["high_activity_auc"] = result["class2_auc"]
    result["high_activity_ap"] = result["class2_ap"]

    return result


# ============================================================
# 14. 训练和验证
# ============================================================

def move_batch(batch):
    return [
        x.to(DEVICE, non_blocking=True)
        for x in batch
    ]


def train_one_epoch(model, loader, criterion, optimizer):
    model.train()

    total_loss = 0.0
    total_n = 0

    for batch in loader:
        esm, mask, mol, sm, enz, y = move_batch(batch)

        optimizer.zero_grad(set_to_none=True)

        logits = model(esm, mask, mol, sm, enz)
        loss = criterion(logits, y)

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(), GRAD_CLIP
        )

        optimizer.step()

        total_loss += loss.item() * len(y)
        total_n += len(y)

    return total_loss / max(total_n, 1)


@torch.no_grad()
def evaluate(model, loader, criterion=None):
    model.eval()

    total_loss = 0.0
    total_n = 0

    ys, ps = [], []

    for batch in loader:
        esm, mask, mol, sm, enz, y = move_batch(batch)

        logits = model(esm, mask, mol, sm, enz)

        if criterion is not None:
            loss = criterion(logits, y)
            total_loss += loss.item() * len(y)

        total_n += len(y)

        ys.append(y.cpu().numpy())
        ps.append(
            torch.softmax(logits, dim=1).cpu().numpy()
        )

    y = np.concatenate(ys)
    probs = np.concatenate(ps)

    result = calculate_metrics(y, probs)

    result["loss"] = (
        total_loss / max(total_n, 1)
        if criterion is not None else np.nan
    )

    return result, y, probs


# ============================================================
# 15. 保存测试结果
# ============================================================

def save_test_results(df, y, probs):
    pred = probs.argmax(axis=1)

    out = df.copy()

    out["True_Class"] = y
    out["Pred_Class"] = pred

    for i in range(3):
        out[f"Prob_Class_{i}"] = probs[:, i]

    out["High_Activity_Probability"] = probs[:, 2]

    pred_path = os.path.join(
        OUT_DIR, "test_predictions.csv"
    )
    out.to_csv(pred_path, index=False, encoding="utf-8-sig")

    # 混淆矩阵
    cm = confusion_matrix(y, pred, labels=[0, 1, 2])

    pd.DataFrame(
        cm,
        index=["True_0", "True_1", "True_2"],
        columns=["Pred_0", "Pred_1", "Pred_2"]
    ).to_csv(
        os.path.join(OUT_DIR, "test_confusion_matrix.csv"),
        encoding="utf-8-sig"
    )

    print("\n========== TEST REPORT ==========")

    print(classification_report(
        y,
        pred,
        labels=[0, 1, 2],
        target_names=[
            "Class0_无酶活",
            "Class1_低酶活",
            "Class2_中高酶活"
        ],
        zero_division=0
    ))

    print("Confusion Matrix:\n", cm)

    test_metrics = calculate_metrics(y, probs)

    print("\nFinal Test Metrics:")
    print(test_metrics)

    # Class 2 Top100
    top_n = min(100, len(y))
    top_idx = np.argsort(-probs[:, 2])[:top_n]

    top = out.iloc[top_idx].copy()

    top.to_csv(
        os.path.join(OUT_DIR, "test_top100_class2.csv"),
        index=False,
        encoding="utf-8-sig"
    )

    hit = int((y[top_idx] == 2).sum())
    total_high = int((y == 2).sum())

    print(f"\nTop{top_n} Class2命中数: {hit}/{top_n}")
    print(f"Top{top_n} Precision: {hit / max(top_n, 1):.4f}")
    print(f"Top{top_n} Recall: {hit / max(total_high, 1):.4f}")

    test_metrics["top100_hit"] = hit
    test_metrics["top100_precision"] = hit / max(top_n, 1)
    test_metrics["top100_recall"] = hit / max(total_high, 1)

    with open(
        os.path.join(OUT_DIR, "test_metrics.json"),
        "w", encoding="utf-8"
    ) as f:
        json.dump(
            {k: float(v) for k, v in test_metrics.items()},
            f, indent=2, ensure_ascii=False
        )

    return test_metrics


# ============================================================
# 16. 主程序
# ============================================================

def main():
    print("Device:", DEVICE)
    print("Task: Activity Three-Class Classification")
    print("Architecture: ESM2 + MolFormer + Dual Concentration")

    train_df, val_df, test_df = load_data()

    # ESM2和MolFormer
    esm, esm_mask, name_map = load_esm()
    mol_map, mol_dim = load_mol()

    # 浓度统计只使用训练集
    stats = get_conc_stats(train_df)

    # Dataset
    train_set = ActivityDataset(
        train_df, esm, esm_mask, name_map, mol_map, stats
    )
    val_set = ActivityDataset(
        val_df, esm, esm_mask, name_map, mol_map, stats
    )
    test_set = ActivityDataset(
        test_df, esm, esm_mask, name_map, mol_map, stats
    )

    train_loader = DataLoader(
        train_set,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=True,
        drop_last=False
    )

    val_loader = DataLoader(
        val_set,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True
    )

    test_loader = DataLoader(
        test_set,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True
    )

    # 模型
    model = ActivityClassifierDualConc(
        esm_dim=1280,
        mol_dim=mol_dim,
        dropout=DROPOUT
    ).to(DEVICE)

    # 类别权重：只根据训练集计算
    counts = train_df["class"].value_counts().reindex(
        [0, 1, 2], fill_value=0
    ).to_numpy()

    if (counts == 0).any():
        raise ValueError(
            f"训练集中存在缺失类别，类别数量: {counts}"
        )

    if AUTO_CLASS_WEIGHT:
        weights = np.sqrt(
            len(train_df) / (3.0 * counts)
        )
        weights = weights / weights.mean()
        weights = np.clip(weights, 0.5, 3.0)
    else:
        weights = np.asarray(
            FIXED_CLASS_WEIGHTS, dtype=np.float32
        )

    print("\n训练集类别数量:", counts)
    print("类别权重:", weights)

    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(
            weights, dtype=torch.float32, device=DEVICE
        ),
        label_smoothing=0.03
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=WEIGHT_DECAY
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=7,
        min_lr=1e-7
    )

    best_score = -1.0
    best_epoch = 0
    wait = 0

    best_path = os.path.join(
        OUT_DIR, "best_model_3class_dual_conc.pth"
    )

    history = []

    # 训练
    for epoch in range(1, EPOCHS + 1):
        train_loss = train_one_epoch(
            model, train_loader, criterion, optimizer
        )

        train_metrics, _, _ = evaluate(
            model, train_loader, criterion
        )

        val_metrics, _, _ = evaluate(
            model, val_loader, criterion
        )

        scheduler.step(val_metrics["macro_f1"])

        lr_now = optimizer.param_groups[0]["lr"]

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "lr": lr_now
        }

        row.update({
            f"train_{k}": v
            for k, v in train_metrics.items()
        })

        row.update({
            f"val_{k}": v
            for k, v in val_metrics.items()
        })

        history.append(row)

        print(
            f"Epoch {epoch:03d}/{EPOCHS} "
            f"| TrainLoss={train_loss:.4f} "
            f"| ValLoss={val_metrics['loss']:.4f} "
            f"| TrainMacroF1={train_metrics['macro_f1']:.4f} "
            f"| ValMacroF1={val_metrics['macro_f1']:.4f} "
            f"| BalAcc={val_metrics['balanced_accuracy']:.4f} "
            f"| C2_F1={val_metrics['class2_f1']:.4f} "
            f"| C2_AP={val_metrics['class2_ap']:.4f} "
            f"| C2_Recall={val_metrics['class2_recall']:.4f} "
            f"| LR={lr_now:.2e}"
        )

        # 以验证集Macro-F1作为初始模型选择标准
        score = val_metrics["macro_f1"]

        if score > best_score + MIN_DELTA:
            best_score = score
            best_epoch = epoch
            wait = 0

            torch.save({
                "model": model.state_dict(),
                "epoch": epoch,
                "best_val_macro_f1": best_score,
                "mol_dim": mol_dim,
                "conc_stats": stats,
                "class_weights": weights.tolist(),
                "enz_unit": ENZ_UNIT,
                "sm_unit": SM_UNIT,
                "class_boundaries": {
                    "class0": "<0.03",
                    "class1": "[0.03,0.15)",
                    "class2": "[0.15,10]"
                }
            }, best_path)

            print("  >>> 保存最佳模型")

        else:
            wait += 1

        if wait >= PATIENCE:
            print(
                f"\nEarly Stopping: epoch={epoch}, "
                f"best_epoch={best_epoch}"
            )
            break

    # 保存训练历史
    pd.DataFrame(history).to_csv(
        os.path.join(OUT_DIR, "training_history.csv"),
        index=False,
        encoding="utf-8-sig"
    )

    print("\n最佳Epoch:", best_epoch)
    print("最佳验证集Macro-F1:", best_score)

    # 加载最佳模型
    if not os.path.isfile(best_path):
        raise RuntimeError("没有生成最佳模型文件")

    ckpt = torch.load(
        best_path, map_location=DEVICE
    )

    model.load_state_dict(ckpt["model"])

    # 最终测试
    test_metrics, y_test, probs = evaluate(
        model, test_loader, criterion
    )

    print("\n========== FINAL TEST METRICS ==========")
    print(test_metrics)

    save_test_results(test_df, y_test, probs)

    print("\n模型和结果保存位置:", OUT_DIR)


if __name__ == "__main__":
    main()
