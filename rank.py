
# -*- coding: utf-8 -*-
import os
import json
import pickle
import random
import warnings
import numpy as np
import pandas as pd
from collections.abc import Mapping
from sklearn.preprocessing import StandardScaler

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score,
    precision_score, recall_score, classification_report,
    confusion_matrix, matthews_corrcoef, cohen_kappa_score
)
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")

# ============================================================
# 1. 路径与参数
# ============================================================
CSV_PATH = "/data/caoying/softwares/酶R2/enzyme_交接20260609/微调/KRD/31k/splits_ECFP4/31K_std.csv"

ESM_DIR = "/data/caoying/softwares/酶R2/enzyme_交接20260609/微调/KRD/31k/ESM_31k_memmap"
ESM_EMB_PATH = os.path.join(ESM_DIR, "emb.npy")
ESM_MASK_PATH = os.path.join(ESM_DIR, "mask.npy")
ESM_NAMES_PATH = os.path.join(ESM_DIR, "names.json")

MOL_PKL_PATH = "/data/caoying/softwares/酶R2/enzyme_交接20260609/微调/测试/data/96SM_std.pkl"

SPLIT_DIR = "/data/caoying/softwares/酶R2/enzyme_交接20260609/微调/KRD/31k/splits_ECFP4"
TRAIN_IDX_PATH = os.path.join(SPLIT_DIR, "train.txt")
VAL_IDX_PATH = os.path.join(SPLIT_DIR, "val.txt")
TEST_IDX_PATH = os.path.join(SPLIT_DIR, "test.txt")

OUTPUT_DIR = "/data/caoying/softwares/酶R2/enzyme_交接20260609/微调/KRD/31k/model_ECFP4_三分类_双浓度"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# CSV列名
ID_COL = "idx"
ENZYME_COL = "Name"
SUBSTRATE_COL = "SM"       # 必须是用于提取MolFormer特征的原始SMILES
LABEL_COL = "Activity"

# 特征维度
ESM_DIM = 1280
MOL_DIM = 768

# 训练参数
SEED = 123
BATCH_SIZE = 128
EPOCHS = 200
LR = 1e-5
WEIGHT_DECAY = 1e-3
DROPOUT = 0.3
PATIENCE = 25
NUM_WORKERS = 2

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# 两列分别为酶浓度(nM)、底物浓度(mM)
def prepare_concentration(train_df, val_df, test_df):
    cols = ["Enzyme Loading(nM)", "SM Loading(mM)"]

    for df in [train_df, val_df, test_df]:
        for col in cols:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    for df in [train_df, val_df, test_df]:
        if df[cols].isna().any().any():
            raise ValueError("浓度数据存在缺失或非数值")
        if (df[cols] <= 0).any().any():
            raise ValueError("浓度必须大于0")

    # 对数变换
    X_train = np.log10(train_df[cols].values)
    X_val = np.log10(val_df[cols].values)
    X_test = np.log10(test_df[cols].values)

    # 只在训练集拟合标准化参数
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)

    return (
        X_train.astype(np.float32),
        X_val.astype(np.float32),
        X_test.astype(np.float32),
        scaler
    )

# ============================================================
# 2. 随机种子
# ============================================================
def seed_everything(seed=123):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


seed_everything(SEED)


# ============================================================
# 3. 基础工具
# ============================================================
def normalize_id(x):
    """统一idx格式，避免1、1.0、'1'匹配失败。"""
    s = str(x).strip()
    try:
        f = float(s)
        if f.is_integer():
            return str(int(f))
    except Exception:
        pass
    return s


def normalize_text(x):
    if pd.isna(x):
        return ""
    return str(x).strip()


def read_split_file(path):
    if not os.path.exists(path):
        raise FileNotFoundError(path)

    values = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            # 兼容每行一个idx，或空格/逗号分隔
            line = line.replace(",", " ")
            values.extend([normalize_id(x) for x in line.split()])

    return set(values)


def canonical_smiles(smiles):
    """仅用于MolFormer特征键匹配，不修改CSV中的原始SMILES。"""
    try:
        from rdkit import Chem
        mol = Chem.MolFromSmiles(str(smiles))
        if mol is None:
            return None
        return Chem.MolToSmiles(mol, canonical=True)
    except Exception:
        return None


# ============================================================
# 4. 加载MolFormer特征
# ============================================================
def collect_smiles_features(obj, result):
    """
    递归提取 {SMILES: 768维向量}。
    兼容外层存在SM、features等嵌套字典的情况。
    """
    if isinstance(obj, Mapping):
        for key, value in obj.items():
            if isinstance(value, Mapping):
                collect_smiles_features(value, result)
            else:
                try:
                    arr = np.asarray(value, dtype=np.float32)
                    if arr.ndim == 1 and arr.size == MOL_DIM:
                        key_str = normalize_text(key)
                        if key_str:
                            result[key_str] = arr
                except Exception:
                    pass

    elif isinstance(obj, (list, tuple)):
        for item in obj:
            collect_smiles_features(item, result)


def load_molformer_features(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"MolFormer文件不存在：{path}")

    with open(path, "rb") as f:
        obj = pickle.load(f)

    result = {}
    collect_smiles_features(obj, result)

    if len(result) == 0:
        raise RuntimeError(
            "没有从MolFormer PKL中提取到768维特征。\n"
            "请检查PKL内部结构，当前加载器预期能找到 "
            "{SMILES: 768维numpy向量} 或嵌套的同类字典。"
        )

    # 同时建立规范化SMILES索引，处理SMILES表示形式不完全一致的问题
    canonical_result = {}
    for smi, feat in result.items():
        can = canonical_smiles(smi)
        if can and can not in canonical_result:
            canonical_result[can] = feat

    print(f"MolFormer特征条目数：{len(result)}")
    print(f"MolFormer规范化SMILES条目数：{len(canonical_result)}")

    return result, canonical_result


def get_mol_feature(smiles, feature_dict, canonical_dict):
    smi = normalize_text(smiles)

    if smi in feature_dict:
        return feature_dict[smi]

    can = canonical_smiles(smi)
    if can and can in canonical_dict:
        return canonical_dict[can]

    return None


# ============================================================
# 5. 读取CSV及既有划分
# ============================================================
print("读取CSV...")
df = pd.read_csv(CSV_PATH, dtype={ID_COL: str})

required_cols = [ID_COL, ENZYME_COL, SUBSTRATE_COL, LABEL_COL]
missing_cols = [c for c in required_cols if c not in df.columns]
if missing_cols:
    raise ValueError(f"CSV缺少必要列：{missing_cols}")

df[ID_COL] = df[ID_COL].map(normalize_id)
df[ENZYME_COL] = df[ENZYME_COL].map(normalize_text)
df[SUBSTRATE_COL] = df[SUBSTRATE_COL].map(normalize_text)
df[LABEL_COL] = pd.to_numeric(df[LABEL_COL], errors="coerce")

if df[ID_COL].duplicated().any():
    dup = df.loc[df[ID_COL].duplicated(keep=False), ID_COL].unique()
    raise ValueError(f"CSV的idx存在重复，示例：{dup[:10]}")

df = df.dropna(subset=[LABEL_COL]).copy()

# 严格按用户指定边界生成三分类标签
def activity_to_class(x):
    if x < 0.03:
        return 0
    elif x < 0.15:
        return 1
    elif x <= 10:
        return 2
    else:
        return -1


df["Class"] = df[LABEL_COL].apply(activity_to_class)

# 超出指定范围的数据不应静默地归入某一类
outside = df[df["Class"] == -1]
if len(outside) > 0:
    raise ValueError(
        f"发现{len(outside)}条Activity大于10的数据，"
        "不属于你定义的三个类别。请先检查这些记录，"
        "明确是否剔除或调整类别范围。"
    )

train_ids = read_split_file(TRAIN_IDX_PATH)
val_ids = read_split_file(VAL_IDX_PATH)
test_ids = read_split_file(TEST_IDX_PATH)

if train_ids & val_ids or train_ids & test_ids or val_ids & test_ids:
    raise ValueError("train、val、test的idx存在交叉，请检查划分文件。")

csv_ids = set(df[ID_COL])
for name, ids in [("train", train_ids), ("val", val_ids), ("test", test_ids)]:
    missing = ids - csv_ids
    if missing:
        raise ValueError(
        
            f"{name}划分文件中有{len(missing)}个idx在CSV中找不到，"
            f"示例：{list(missing)[:10]}"
        )

df_train = df[df[ID_COL].isin(train_ids)].copy()
df_val = df[df[ID_COL].isin(val_ids)].copy()
df_test = df[df[ID_COL].isin(test_ids)].copy()

# ============================================================
# 浓度数据处理
# ============================================================
X_train_conc, X_val_conc, X_test_conc, conc_scaler = prepare_concentration(
    df_train, df_val, df_test
)

np.savez(
    os.path.join(OUTPUT_DIR, "concentration_scaler.npz"),
    mean=conc_scaler.mean_,
    scale=conc_scaler.scale_
)

print("浓度特征处理完成：")
print("Train:", X_train_conc.shape)
print("Val:", X_val_conc.shape)
print("Test:", X_test_conc.shape)

print("\n========== 原始划分统计 ==========")
print(f"Train: {len(df_train)}")
print(f"Val:   {len(df_val)}")
print(f"Test:  {len(df_test)}")

def print_class_distribution(data, name):
    counts = data["Class"].value_counts().reindex([0, 1, 2], fill_value=0)
    print(f"\n{name}类别分布：")
    for cls, label in enumerate(["无活性", "低活性", "中高活性"]):
        n = int(counts.loc[cls])
        pct = n / max(len(data), 1) * 100
        print(f"Class {cls} ({label}): {n:6d} ({pct:6.2f}%)")

print_class_distribution(df_train, "Train")
print_class_distribution(df_val, "Val")
print_class_distribution(df_test, "Test")


# ============================================================
# 6. 加载ESM2特征
# ============================================================
print("\n加载ESM2 memmap...")
if not all(os.path.exists(p) for p in [
    ESM_EMB_PATH, ESM_MASK_PATH, ESM_NAMES_PATH
]):
    raise FileNotFoundError("ESM2文件夹中缺少emb.npy、mask.npy或names.json")

esm_emb = np.load(ESM_EMB_PATH, mmap_mode="r")
esm_mask = np.load(ESM_MASK_PATH, mmap_mode="r")

with open(ESM_NAMES_PATH, "r", encoding="utf-8") as f:
    esm_names = json.load(f)

if esm_emb.ndim != 3 or esm_emb.shape[1:] != (400, ESM_DIM):
    raise ValueError(f"ESM emb.npy形状异常：{esm_emb.shape}")

if esm_mask.shape != esm_emb.shape[:2]:
    raise ValueError(f"ESM mask.npy形状异常：{esm_mask.shape}")

if len(esm_names) != esm_emb.shape[0]:
    raise ValueError("names.json数量与emb.npy第一维不一致")

# Name -> ESM行号
esm_name_to_idx = {}
for i, name in enumerate(esm_names):
    key = normalize_text(name)
    if key not in esm_name_to_idx:
        esm_name_to_idx[key] = i

# 每个独立酶只池化一次，避免30K样本重复计算
unique_enzymes = df[ENZYME_COL].unique()
enzyme_features = {}

for name in unique_enzymes:
    if name not in esm_name_to_idx:
        raise KeyError(f"ESM2中找不到酶：{name}")

    i = esm_name_to_idx[name]
    emb = np.asarray(esm_emb[i], dtype=np.float32)
    mask = np.asarray(esm_mask[i]).astype(bool)

    if mask.sum() == 0:
        raise ValueError(f"酶{name}的ESM mask全为0")

    pooled = emb[mask].mean(axis=0)
    enzyme_features[name] = pooled.astype(np.float32)

print(f"ESM2特征匹配酶数量：{len(enzyme_features)}")
print(f"ESM2特征维度：{ESM_DIM}")


# ============================================================
# 7. 加载MolFormer并匹配底物
# ============================================================
mol_feature_dict, mol_canonical_dict = load_molformer_features(MOL_PKL_PATH)

substrate_features = {}
missing_smiles = []

for smi in df[SUBSTRATE_COL].unique():
    feat = get_mol_feature(smi, mol_feature_dict, mol_canonical_dict)
    if feat is None:
        missing_smiles.append(smi)
    else:
        substrate_features[smi] = np.asarray(feat, dtype=np.float32)

if missing_smiles:
    raise KeyError(
        f"有{len(missing_smiles)}个底物无法匹配MolFormer特征。\n"
        f"示例SMILES：{missing_smiles[:10]}\n"
        "请检查CSV的SM列与MolFormer特征PKL中的SMILES键是否一致。"
    )

print(f"MolFormer匹配底物数量：{len(substrate_features)}")
print(f"MolFormer特征维度：{MOL_DIM}")

# 检查特征数值
for name, feat in list(enzyme_features.items())[:3]:
    if not np.isfinite(feat).all():
        raise ValueError(f"酶{name}的ESM特征存在NaN或Inf")

for smi, feat in list(substrate_features.items())[:3]:
    if feat.shape != (MOL_DIM,) or not np.isfinite(feat).all():
        raise ValueError(f"底物特征异常：{smi}")


# ============================================================
# 8. 构建数据集
# ============================================================
class ActivityDataset(Dataset):
    def __init__(self, data, enzyme_dict, substrate_dict, conc_array):
        self.enz = torch.tensor(
            np.stack([enzyme_dict[x] for x in data["Name"]]),
            dtype=torch.float32
        )
        self.sub = torch.tensor(
            np.stack([substrate_dict[x] for x in data["SM"]]),
            dtype=torch.float32
        )
        self.conc = torch.tensor(conc_array, dtype=torch.float32)
        self.labels = torch.tensor(
            data["Class"].values, dtype=torch.long
        )

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.enz[idx], self.sub[idx], self.conc[idx], self.labels[idx]


train_dataset = ActivityDataset(df_train, enzyme_features, substrate_features, X_train_conc)
val_dataset = ActivityDataset(df_val, enzyme_features, substrate_features, X_val_conc)
test_dataset = ActivityDataset(df_test, enzyme_features, substrate_features, X_test_conc)

train_loader = DataLoader(
    train_dataset, batch_size=BATCH_SIZE, shuffle=True,
    num_workers=NUM_WORKERS, pin_memory=True
)
val_loader = DataLoader(
    val_dataset, batch_size=BATCH_SIZE, shuffle=False,
    num_workers=NUM_WORKERS, pin_memory=True
)
test_loader = DataLoader(
    test_dataset, batch_size=BATCH_SIZE, shuffle=False,
    num_workers=NUM_WORKERS, pin_memory=True
)


# ============================================================
# 9. 三分类模型
# ============================================================
class ActivityClassifier(nn.Module):
    def __init__(self, esm_dim=1280, mol_dim=768, conc_dim=2, dropout=0.3):
        super().__init__()

        # 酶特征
        self.esm_proj = nn.Sequential(
            nn.Linear(esm_dim, 128),
            nn.LayerNorm(128),
            nn.GELU()
        )

        # 底物特征
        self.mol_proj = nn.Sequential(
            nn.Linear(mol_dim, 128),
            nn.LayerNorm(128),
            nn.GELU()
        )

        # 双浓度分支
        self.conc_proj = nn.Sequential(
            nn.Linear(conc_dim, 16),
            nn.LayerNorm(16),
            nn.GELU(),
            nn.Dropout(dropout)
        )

        # 酶-底物交互 + 浓度特征
        fusion_dim = 128 * 4 + 16

        self.classifier = nn.Sequential(
            nn.Linear(fusion_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 3)
        )

    def forward(self, esm, mol, conc):
        e = self.esm_proj(esm)
        s = self.mol_proj(mol)
        c = self.conc_proj(conc)

        # 显式酶-底物交互
        interaction_mul = e * s
        interaction_abs = torch.abs(e - s)

        fused = torch.cat(
            [e, s, interaction_mul, interaction_abs, c],
            dim=1
        )

        return self.classifier(fused)



model = ActivityClassifier(
    esm_dim=ESM_DIM,
    mol_dim=MOL_DIM,
    dropout=DROPOUT
).to(DEVICE)

print("\n模型参数量：", sum(p.numel() for p in model.parameters()))


# ============================================================
# 10. 类别权重
# ============================================================
train_counts = (
    df_train["Class"].value_counts()
    .reindex([0, 1, 2], fill_value=0)
    .values.astype(np.float32)
)

if np.any(train_counts == 0):
    raise ValueError(
        f"训练集中至少有一个类别没有样本：{train_counts.tolist()}，"
        "无法正常训练三分类模型。"
    )

# 采用逆平方根频率，避免普通逆频率权重过度放大少数类
class_weights = 1.0 / np.sqrt(train_counts)
class_weights = class_weights / class_weights.mean()
class_weights = torch.tensor(class_weights, dtype=torch.float32, device=DEVICE)

print("训练集类别数量：", train_counts.astype(int).tolist())
print("类别权重：", class_weights.detach().cpu().numpy())

criterion = nn.CrossEntropyLoss(weight=class_weights)

optimizer = torch.optim.AdamW(
    model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY
)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode="min", factor=0.5, patience=6, min_lr=1e-6
)


# ============================================================
# 11. 训练与评价函数
# ============================================================
def run_epoch(model, loader, criterion, optimizer=None):
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    total_loss = 0.0
    all_labels = []
    all_preds = []

    for esm, mol, conc, labels in loader:
        esm = esm.to(DEVICE, non_blocking=True)
        mol = mol.to(DEVICE, non_blocking=True)
        conc = conc.to(DEVICE, non_blocking=True)
        labels = labels.to(DEVICE, non_blocking=True)

        if is_train:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(is_train):
            logits = model(esm, mol, conc)
            loss = criterion(logits, labels)

            if is_train:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

        total_loss += loss.item() * labels.size(0)

        preds = torch.argmax(logits, dim=1)
        all_labels.extend(labels.detach().cpu().numpy())
        all_preds.extend(preds.detach().cpu().numpy())

    avg_loss = total_loss / max(len(loader.dataset), 1)

    metrics = {
        "loss": avg_loss,
        "accuracy": accuracy_score(all_labels, all_preds),
        "balanced_accuracy": balanced_accuracy_score(all_labels, all_preds),
        "macro_f1": f1_score(
            all_labels, all_preds, average="macro", zero_division=0
        ),
        "weighted_f1": f1_score(
            all_labels, all_preds, average="weighted", zero_division=0
        ),
        "macro_precision": precision_score(
            all_labels, all_preds, average="macro", zero_division=0
        ),
        "macro_recall": recall_score(
            all_labels, all_preds, average="macro", zero_division=0
        )
    }

    return metrics, np.asarray(all_labels), np.asarray(all_preds)


# ============================================================
# 12. 模型训练
# ============================================================
best_val_f1 = -1.0
best_val_loss = float("inf")
best_epoch = 0
early_stop_counter = 0

history = []

best_model_path = os.path.join(OUTPUT_DIR, "best_model.pth")

print("\n========== 开始训练 ==========")

for epoch in range(1, EPOCHS + 1):
    train_metrics, _, _ = run_epoch(
        model, train_loader, criterion, optimizer
    )

    val_metrics, _, _ = run_epoch(
        model, val_loader, criterion, optimizer=None
    )

    scheduler.step(val_metrics["loss"])

    current_lr = optimizer.param_groups[0]["lr"]

    history.append({
        "epoch": epoch,
        "train_loss": train_metrics["loss"],
        "val_loss": val_metrics["loss"],
        "train_accuracy": train_metrics["accuracy"],
        "val_accuracy": val_metrics["accuracy"],
        "train_balanced_accuracy": train_metrics["balanced_accuracy"],
        "val_balanced_accuracy": val_metrics["balanced_accuracy"],
        "train_macro_f1": train_metrics["macro_f1"],
        "val_macro_f1": val_metrics["macro_f1"],
        "lr": current_lr
    })

    print(
        f"Epoch {epoch:03d}/{EPOCHS} | "
        f"Train Loss {train_metrics['loss']:.4f} | "
        f"Val Loss {val_metrics['loss']:.4f} | "
        f"Train Acc {train_metrics['accuracy']:.4f} | "
        f"Val Acc {val_metrics['accuracy']:.4f} | "
        f"Val BAcc {val_metrics['balanced_accuracy']:.4f} | "
        f"Val Macro-F1 {val_metrics['macro_f1']:.4f} | "
        f"LR {current_lr:.2e}"
    )

    # 首先按验证集Macro-F1选模；相同时优先选择Val Loss更低的模型
    improved = (
        val_metrics["macro_f1"] > best_val_f1
        or (
            np.isclose(val_metrics["macro_f1"], best_val_f1)
            and val_metrics["loss"] < best_val_loss
        )
    )

    if improved:
        best_val_f1 = val_metrics["macro_f1"]
        best_val_loss = val_metrics["loss"]
        best_epoch = epoch
        early_stop_counter = 0

        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "best_val_macro_f1": best_val_f1,
            "best_val_loss": best_val_loss,
            "class_weights": class_weights.detach().cpu()
        }, best_model_path)

        print(f"  --> 保存最佳模型：{best_model_path}")

    else:
        early_stop_counter += 1

    if early_stop_counter >= PATIENCE:
        print(f"\n早停：连续{PATIENCE}轮验证集没有改善。")
        break

print(f"\n最佳Epoch：{best_epoch}")
print(f"最佳Val Macro-F1：{best_val_f1:.4f}")


# ============================================================
# 13. 加载最佳权重
# ============================================================
checkpoint = torch.load(best_model_path, map_location=DEVICE)
model.load_state_dict(checkpoint["model_state_dict"])
print(f"已加载最佳模型 Epoch={checkpoint['epoch']}")


# ============================================================
# 14. 最终评价
# ============================================================
def evaluate_and_save(model, loader, data, name):
    metrics, y_true, y_pred = run_epoch(
        model, loader, criterion, optimizer=None
    )

    print(f"\n========== {name}最终评价 ==========")
    for k, v in metrics.items():
        print(f"{k}: {v:.6f}")

    print("\n分类报告：")
    print(classification_report(
        y_true, y_pred,
        labels=[0, 1, 2],
        target_names=["无活性", "低活性", "中高活性"],
        digits=4,
        zero_division=0
    ))

    print("MCC:", matthews_corrcoef(y_true, y_pred))
    print("Cohen Kappa:", cohen_kappa_score(y_true, y_pred))

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    cm_df = pd.DataFrame(
        cm,
        index=["真实无活性", "真实低活性", "真实中高活性"],
        columns=["预测无活性", "预测低活性", "预测中高活性"]
    )

    cm_df.to_csv(
        os.path.join(OUTPUT_DIR, f"{name}_confusion_matrix.csv"),
        encoding="utf-8-sig"
    )

    plt.figure(figsize=(7, 6))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["无活性", "低活性", "中高活性"],
        yticklabels=["无活性", "低活性", "中高活性"]
    )
    plt.xlabel("预测类别")
    plt.ylabel("真实类别")
    plt.title(f"{name} Confusion Matrix")
    plt.tight_layout()
    plt.savefig(
        os.path.join(OUTPUT_DIR, f"{name}_confusion_matrix.png"),
        dpi=300
    )
    plt.close()

    # 导出每条样本的真实类别、预测类别及预测概率
    probs_list = []
    model.eval()
    with torch.no_grad():
        for esm, mol, conc, label in loader:
            esm = esm.to(DEVICE)
            mol = mol.to(DEVICE)
            conc = conc.to(DEVICE)

            logits = model(esm, mol, conc)
            probs_list.append(torch.softmax(logits, dim=1).cpu().numpy())

    probs = np.concatenate(probs_list, axis=0)

    result = data[[ID_COL, ENZYME_COL, SUBSTRATE_COL, LABEL_COL]].copy()
    result["Class_true"] = y_true
    result["Class_pred"] = y_pred
    result["Prob_class0"] = probs[:, 0]
    result["Prob_class1"] = probs[:, 1]
    result["Prob_class2"] = probs[:, 2]

    result.to_csv(
        os.path.join(OUTPUT_DIR, f"{name}_predictions.csv"),
        index=False,
        encoding="utf-8-sig"
    )

    return metrics


# 分别评价训练集、验证集和测试集
train_final_metrics = evaluate_and_save(
    model, train_loader, df_train, "Train"
)
val_final_metrics = evaluate_and_save(
    model, val_loader, df_val, "Val"
)
test_final_metrics = evaluate_and_save(
    model, test_loader, df_test, "Test"
)


# ============================================================
# 15. 保存训练记录
# ============================================================
history_df = pd.DataFrame(history)
history_df.to_csv(
    os.path.join(OUTPUT_DIR, "training_history.csv"),
    index=False,
    encoding="utf-8-sig"
)

plt.figure(figsize=(8, 5))
plt.plot(history_df["epoch"], history_df["train_loss"], label="Train Loss")
plt.plot(history_df["epoch"], history_df["val_loss"], label="Val Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "loss_curve.png"), dpi=300)
plt.close()

plt.figure(figsize=(8, 5))
plt.plot(history_df["epoch"], history_df["train_macro_f1"], label="Train Macro-F1")
plt.plot(history_df["epoch"], history_df["val_macro_f1"], label="Val Macro-F1")
plt.xlabel("Epoch")
plt.ylabel("Macro-F1")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "macro_f1_curve.png"), dpi=300)
plt.close()

print("\n========== 训练完成 ==========")
print("最佳模型：", best_model_path)
print("结果保存目录：", OUTPUT_DIR)
