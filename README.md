
# -*- coding: utf-8 -*-
import os, json, pickle, random, warnings
import numpy as np
import pandas as pd
from collections.abc import Mapping

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score,
    precision_score, recall_score, classification_report,
    confusion_matrix, matthews_corrcoef, cohen_kappa_score
)

import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")

# ============================================================
# 1. 路径配置
# ============================================================
CSV_PATH = "/data/caoying/softwares/酶R2/enzyme_交接20260609/微调/KRD/30K/30k_std.csv"

ESM_DIR = "/data/caoying/softwares/酶R2/enzyme_交接20260609/微调/KRD/30K/ESM_memmap"
ESM_EMB_PATH = os.path.join(ESM_DIR, "emb.npy")
ESM_MASK_PATH = os.path.join(ESM_DIR, "mask.npy")
ESM_NAMES_PATH = os.path.join(ESM_DIR, "names.json")

MOL_PKL_PATH = "/data/caoying/softwares/酶R2/enzyme_交接20260609/微调/KRD/30K/SM.pkl"

SPLIT_DIR = "/data/caoying/softwares/酶R2/enzyme_交接20260609/微调/KRD/30K/splits_ECFP4"
TRAIN_IDX_PATH = os.path.join(SPLIT_DIR, "train.txt")
VAL_IDX_PATH = os.path.join(SPLIT_DIR, "val.txt")
TEST_IDX_PATH = os.path.join(SPLIT_DIR, "test.txt")

OUTPUT_DIR = "/data/caoying/softwares/酶R2/enzyme_交接20260609/微调/KRD/30K/model_ECFP4_三分类_酶浓度"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================
# 2. CSV列名及单位
# ============================================================
ID_COL = "idx"
ENZYME_COL = "Name"
SUBSTRATE_COL = "SM"
LABEL_COL = "Activity"

# 按照实际CSV修改
ENZ_CONC_COL = "Enzyme Loading(nM)"

# 支持 nM、uM、mM、M
ENZ_CONC_UNIT = "nM"

ESM_DIM = 1280
MOL_DIM = 768

# ============================================================
# 3. 训练参数
# ============================================================
SEED = 123
BATCH_SIZE = 128
EPOCHS = 200
LR = 2e-4
WEIGHT_DECAY = 1e-4
DROPOUT = 0.35
PATIENCE = 25
NUM_WORKERS = 0

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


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
# 4. 基础工具
# ============================================================
def normalize_id(x):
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

    result = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            result.extend([
                normalize_id(x)
                for x in line.replace(",", " ").split()
            ])
    return set(result)


def canonical_smiles(smiles):
    try:
        from rdkit import Chem
        mol = Chem.MolFromSmiles(str(smiles))
        if mol is None:
            return None
        return Chem.MolToSmiles(mol, canonical=True)
    except Exception:
        return None


# ============================================================
# 5. 加载MolFormer特征
# ============================================================
def collect_smiles_features(obj, result):
    if isinstance(obj, Mapping):
        for key, value in obj.items():
            if isinstance(value, Mapping):
                collect_smiles_features(value, result)
            else:
                try:
                    arr = np.asarray(value, dtype=np.float32)
                    if arr.shape == (MOL_DIM,):
                        key = normalize_text(key)
                        if key:
                            result[key] = arr
                except Exception:
                    pass

    elif isinstance(obj, (list, tuple)):
        for item in obj:
            collect_smiles_features(item, result)


def load_molformer_features(path):
    if not os.path.exists(path):
        raise FileNotFoundError(path)

    with open(path, "rb") as f:
        obj = pickle.load(f)

    features = {}
    collect_smiles_features(obj, features)

    if len(features) == 0:
        raise RuntimeError(
            "没有提取到MolFormer的768维特征。"
            "请检查PKL内部结构。"
        )

    canonical_features = {}
    for smi, feat in features.items():
        can = canonical_smiles(smi)
        if can and can not in canonical_features:
            canonical_features[can] = feat

    print("MolFormer特征条目数:", len(features))
    print("规范化SMILES条目数:", len(canonical_features))

    return features, canonical_features


def get_mol_feature(smiles, features, canonical_features):
    smi = normalize_text(smiles)

    if smi in features:
        return features[smi]

    can = canonical_smiles(smi)
    if can and can in canonical_features:
        return canonical_features[can]

    return None


# ============================================================
# 6. 读取数据和三分类标签
# ============================================================
print("读取数据...")

df = pd.read_csv(CSV_PATH, dtype={ID_COL: str})

required_cols = [
    ID_COL, ENZYME_COL, SUBSTRATE_COL,
    LABEL_COL, ENZ_CONC_COL
]

missing_cols = [c for c in required_cols if c not in df.columns]
if missing_cols:
    raise ValueError(
        f"CSV缺少列：{missing_cols}\n"
        f"当前CSV列名：{df.columns.tolist()}"
    )

df[ID_COL] = df[ID_COL].map(normalize_id)
df[ENZYME_COL] = df[ENZYME_COL].map(normalize_text)
df[SUBSTRATE_COL] = df[SUBSTRATE_COL].map(normalize_text)

df[LABEL_COL] = pd.to_numeric(df[LABEL_COL], errors="coerce")
df[ENZ_CONC_COL] = pd.to_numeric(
    df[ENZ_CONC_COL], errors="coerce"
)

if df[ID_COL].duplicated().any():
    raise ValueError("CSV的idx存在重复，请检查样本编号。")

df = df.dropna(
    subset=[LABEL_COL, ENZ_CONC_COL]
).copy()

if (df[ENZ_CONC_COL] <= 0).any():
    raise ValueError("酶浓度必须大于0，不能直接进行log10变换。")

if (df[LABEL_COL] < 0).any():
    raise ValueError("Activity存在负值，请先检查数据。")


# Activity三分类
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

if (df["Class"] == -1).any():
    n = int((df["Class"] == -1).sum())
    raise ValueError(
        f"发现{n}条Activity大于10的数据，"
        "请先确定是否剔除或调整分类范围。"
    )

print("\n全部数据类别分布：")
print(df["Class"].value_counts().sort_index())


# ============================================================
# 7. 读取既有ECFP4划分
# ============================================================
train_ids = read_split_file(TRAIN_IDX_PATH)
val_ids = read_split_file(VAL_IDX_PATH)
test_ids = read_split_file(TEST_IDX_PATH)

if train_ids & val_ids or train_ids & test_ids or val_ids & test_ids:
    raise ValueError("三个划分文件存在idx交叉。")

csv_ids = set(df[ID_COL])

for name, ids in [
    ("train", train_ids), ("val", val_ids), ("test", test_ids)
]:
    missing = ids - csv_ids
    if missing:
        raise ValueError(
            f"{name}中有{len(missing)}个idx在CSV中不存在，"
            f"示例：{list(missing)[:10]}"
        )

df_train = df[df[ID_COL].isin(train_ids)].copy()
df_val = df[df[ID_COL].isin(val_ids)].copy()
df_test = df[df[ID_COL].isin(test_ids)].copy()

if min(len(df_train), len(df_val), len(df_test)) == 0:
    raise ValueError("训练集、验证集或测试集为空。")

# 检查划分文件与CSV是否完全对应
assigned_ids = train_ids | val_ids | test_ids
unused_ids = csv_ids - assigned_ids

print("\n========== 数据划分 ==========")
print("Train:", len(df_train))
print("Val:", len(df_val))
print("Test:", len(df_test))
print("未进入三个划分文件的CSV样本:", len(unused_ids))


def print_distribution(data, name):
    counts = data["Class"].value_counts().reindex(
        [0, 1, 2], fill_value=0
    )
    print(f"\n{name}类别分布:")
    for i, label in enumerate(["无活性", "低活性", "中高活性"]):
        n = int(counts[i])
        print(
            f"Class {i} {label}: {n} "
            f"({n / max(len(data), 1) * 100:.2f}%)"
        )


print_distribution(df_train, "Train")
print_distribution(df_val, "Val")
print_distribution(df_test, "Test")


# ============================================================
# 8. 酶浓度处理
# ============================================================
unit_factor = {
    "nM": 1.0,
    "uM": 1e3,
    "mM": 1e6,
    "M": 1e9
}

if ENZ_CONC_UNIT not in unit_factor:
    raise ValueError("ENZ_CONC_UNIT必须是nM、uM、mM或M。")

def prepare_enzyme_concentration(train_df, val_df, test_df):
    factor = unit_factor[ENZ_CONC_UNIT]

    train_raw = train_df[ENZ_CONC_COL].values.astype(np.float64)
    val_raw = val_df[ENZ_CONC_COL].values.astype(np.float64)
    test_raw = test_df[ENZ_CONC_COL].values.astype(np.float64)

    # 统一转成nM
    train_nm = train_raw * factor
    val_nm = val_raw * factor
    test_nm = test_raw * factor

    if np.any(train_nm <= 0) or np.any(val_nm <= 0) or np.any(test_nm <= 0):
        raise ValueError("酶浓度必须为正数。")

    # log10变换
    train_log = np.log10(train_nm).reshape(-1, 1)
    val_log = np.log10(val_nm).reshape(-1, 1)
    test_log = np.log10(test_nm).reshape(-1, 1)

    # 只在训练集拟合标准化参数
    scaler = StandardScaler()
    train_x = scaler.fit_transform(train_log)
    val_x = scaler.transform(val_log)
    test_x = scaler.transform(test_log)

    # 保存标准化参数
    np.savez(
        os.path.join(OUTPUT_DIR, "enzyme_concentration_scaler.npz"),
        mean=scaler.mean_,
        scale=scaler.scale_,
        unit=ENZ_CONC_UNIT,
        unit_factor=factor
    )

    print("\n酶浓度统计（统一为nM）:")
    print(
        "Train:",
        np.min(train_nm), np.median(train_nm), np.max(train_nm)
    )
    print(
        "Val:",
        np.min(val_nm), np.median(val_nm), np.max(val_nm)
    )
    print(
        "Test:",
        np.min(test_nm), np.median(test_nm), np.max(test_nm)
    )

    return (
        train_x.astype(np.float32),
        val_x.astype(np.float32),
        test_x.astype(np.float32)
    )


train_conc, val_conc, test_conc = prepare_enzyme_concentration(
    df_train, df_val, df_test
)


# ============================================================
# 9. 加载ESM2特征
# ============================================================
print("\n加载ESM2特征...")

for path in [ESM_EMB_PATH, ESM_MASK_PATH, ESM_NAMES_PATH]:
    if not os.path.exists(path):
        raise FileNotFoundError(path)

esm_emb = np.load(ESM_EMB_PATH, mmap_mode="r")
esm_mask = np.load(ESM_MASK_PATH, mmap_mode="r")

with open(ESM_NAMES_PATH, "r", encoding="utf-8") as f:
    esm_names = json.load(f)

if esm_emb.ndim != 3 or esm_emb.shape[1:] != (400, ESM_DIM):
    raise ValueError(f"ESM emb形状错误：{esm_emb.shape}")

if esm_mask.shape != esm_emb.shape[:2]:
    raise ValueError(f"ESM mask形状错误：{esm_mask.shape}")

if len(esm_names) != esm_emb.shape[0]:
    raise ValueError("ESM names数量与emb.npy不一致。")

esm_name_to_idx = {}
for i, name in enumerate(esm_names):
    key = normalize_text(name)
    if key in esm_name_to_idx:
        raise ValueError(f"ESM names.json存在重复名称：{key}")
    esm_name_to_idx[key] = i

enzyme_features = {}

for name in df[ENZYME_COL].unique():
    if name not in esm_name_to_idx:
        raise KeyError(f"ESM2找不到酶：{name}")

    i = esm_name_to_idx[name]

    emb = np.asarray(esm_emb[i], dtype=np.float32)
    mask = np.asarray(esm_mask[i]).astype(bool)

    if mask.sum() == 0:
        raise ValueError(f"{name}的ESM mask全为0。")

    pooled = emb[mask].mean(axis=0)

    if not np.isfinite(pooled).all():
        raise ValueError(f"{name}的ESM特征存在NaN/Inf。")

    enzyme_features[name] = pooled.astype(np.float32)

print("ESM2匹配酶数量:", len(enzyme_features))


# ============================================================
# 10. 加载MolFormer特征
# ============================================================
print("\n加载MolFormer特征...")

mol_features, mol_canonical_features = load_molformer_features(
    MOL_PKL_PATH
)

substrate_features = {}
missing_smiles = []

for smi in df[SUBSTRATE_COL].unique():
    feat = get_mol_feature(
        smi, mol_features, mol_canonical_features
    )

    if feat is None:
        missing_smiles.append(smi)
    else:
        feat = np.asarray(feat, dtype=np.float32)

        if feat.shape != (MOL_DIM,) or not np.isfinite(feat).all():
            raise ValueError(f"MolFormer特征异常：{smi}")

        substrate_features[smi] = feat

if missing_smiles:
    raise KeyError(
        f"{len(missing_smiles)}个SMILES未匹配到MolFormer特征，"
        f"示例：{missing_smiles[:10]}"
    )

print("MolFormer匹配底物数量:", len(substrate_features))


# ============================================================
# 11. 构建Dataset
# ============================================================
class ActivityDataset(Dataset):
    def __init__(
        self, data, enzyme_dict, substrate_dict, concentration
    ):
        self.enz = torch.tensor(
            np.stack([
                enzyme_dict[x] for x in data[ENZYME_COL]
            ]),
            dtype=torch.float32
        )

        self.sub = torch.tensor(
            np.stack([
                substrate_dict[x] for x in data[SUBSTRATE_COL]
            ]),
            dtype=torch.float32
        )

        self.conc = torch.tensor(
            concentration, dtype=torch.float32
        )

        self.labels = torch.tensor(
            data["Class"].values, dtype=torch.long
        )

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return (
            self.enz[index],
            self.sub[index],
            self.conc[index],
            self.labels[index]
        )


train_dataset = ActivityDataset(
    df_train, enzyme_features, substrate_features, train_conc
)
val_dataset = ActivityDataset(
    df_val, enzyme_features, substrate_features, val_conc
)
test_dataset = ActivityDataset(
    df_test, enzyme_features, substrate_features, test_conc
)

train_loader = DataLoader(
    train_dataset, batch_size=BATCH_SIZE,
    shuffle=True, num_workers=NUM_WORKERS,
    pin_memory=True
)

val_loader = DataLoader(
    val_dataset, batch_size=BATCH_SIZE,
    shuffle=False, num_workers=NUM_WORKERS,
    pin_memory=True
)

test_loader = DataLoader(
    test_dataset, batch_size=BATCH_SIZE,
    shuffle=False, num_workers=NUM_WORKERS,
    pin_memory=True
)


# ============================================================
# 12. 少数据轻量级融合模型
# ============================================================
class ActivityClassifierWithConc(nn.Module):
    def __init__(
        self, esm_dim=1280, mol_dim=768,
        conc_dim=1, dropout=0.35
    ):
        super().__init__()

        self.esm_proj = nn.Sequential(
            nn.Linear(esm_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(dropout)
        )

        self.mol_proj = nn.Sequential(
            nn.Linear(mol_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(dropout)
        )

        # 只有酶浓度，不加入固定的底物浓度
        self.conc_proj = nn.Sequential(
            nn.Linear(conc_dim, 8),
            nn.LayerNorm(8),
            nn.GELU(),
            nn.Dropout(dropout)
        )

        fusion_dim = 128 * 4 + 8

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

        # 酶-底物显式交互
        interaction_mul = e * s
        interaction_abs = torch.abs(e - s)

        fused = torch.cat(
            [e, s, interaction_mul, interaction_abs, c],
            dim=1
        )

        return self.classifier(fused)


model = ActivityClassifierWithConc(
    esm_dim=ESM_DIM,
    mol_dim=MOL_DIM,
    conc_dim=1,
    dropout=DROPOUT
).to(DEVICE)

print("\n模型参数量:", sum(p.numel() for p in model.parameters()))


# ============================================================
# 13. 类别权重
# ============================================================
counts = (
    df_train["Class"].value_counts()
    .reindex([0, 1, 2], fill_value=0)
    .values.astype(np.float32)
)

if np.any(counts == 0):
    raise ValueError(
        f"训练集缺少某一类别：{counts.tolist()}"
    )

# 逆平方根权重，避免少数类权重过大
weights = 1.0 / np.sqrt(counts)
weights = weights / weights.mean()

class_weights = torch.tensor(
    weights, dtype=torch.float32, device=DEVICE
)

print("训练集类别数量:", counts.astype(int).tolist())
print("类别权重:", class_weights.cpu().numpy())

criterion = nn.CrossEntropyLoss(weight=class_weights)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LR,
    weight_decay=WEIGHT_DECAY
)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="max",
    factor=0.5,
    patience=6,
    min_lr=1e-6
)


# ============================================================
# 14. 训练与评价函数
# ============================================================
def run_epoch(model, loader, optimizer=None):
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
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), max_norm=1.0
                )
                optimizer.step()

        total_loss += loss.item() * labels.size(0)

        preds = logits.argmax(dim=1)

        all_labels.extend(labels.detach().cpu().numpy())
        all_preds.extend(preds.detach().cpu().numpy())

    y_true = np.asarray(all_labels)
    y_pred = np.asarray(all_preds)

    metrics = {
        "loss": total_loss / max(len(loader.dataset), 1),
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(
            y_true, y_pred, average="macro", zero_division=0
        ),
        "weighted_f1": f1_score(
            y_true, y_pred, average="weighted", zero_division=0
        ),
        "macro_precision": precision_score(
            y_true, y_pred, average="macro", zero_division=0
        ),
        "macro_recall": recall_score(
            y_true, y_pred, average="macro", zero_division=0
        )
    }

    return metrics, y_true, y_pred


# ============================================================
# 15. 训练模型
# ============================================================
best_val_f1 = -1.0
best_val_loss = float("inf")
best_epoch = 0
early_stop_counter = 0

history = []
best_model_path = os.path.join(
    OUTPUT_DIR, "best_model_with_conc.pth"
)

print("\n========== 开始训练 ==========")

for epoch in range(1, EPOCHS + 1):

    train_metrics, _, _ = run_epoch(
        model, train_loader, optimizer
    )

    val_metrics, _, _ = run_epoch(
        model, val_loader, optimizer=None
    )

    # 以Macro-F1为主要选模标准
    scheduler.step(val_metrics["macro_f1"])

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
        f"Epoch {epoch:03d} | "
        f"Train Loss={train_metrics['loss']:.4f} | "
        f"Val Loss={val_metrics['loss']:.4f} | "
        f"Train Acc={train_metrics['accuracy']:.4f} | "
        f"Val Acc={val_metrics['accuracy']:.4f} | "
        f"Val BAcc={val_metrics['balanced_accuracy']:.4f} | "
        f"Val Macro-F1={val_metrics['macro_f1']:.4f} | "
        f"LR={current_lr:.2e}"
    )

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
            "best_val_macro_f1": best_val_f1,
            "best_val_loss": best_val_loss,
            "class_weights": class_weights.cpu()
        }, best_model_path)

        print("  --> 保存最佳模型")

    else:
        early_stop_counter += 1

    if early_stop_counter >= PATIENCE:
        print(f"\n早停：连续{PATIENCE}轮验证集未改善。")
        break


print("\n最佳Epoch:", best_epoch)
print("最佳验证集Macro-F1:", best_val_f1)


# ============================================================
# 16. 加载最佳模型
# ============================================================
checkpoint = torch.load(best_model_path, map_location=DEVICE)
model.load_state_dict(checkpoint["model_state_dict"])
print("已加载最佳模型。")


# ============================================================
# 17. 最终评价和预测结果导出
# ============================================================
def evaluate_and_save(model, loader, data, name):
    metrics, y_true, y_pred = run_epoch(
        model, loader, optimizer=None
    )

    print(f"\n========== {name} ==========")
    for key, value in metrics.items():
        print(f"{key}: {value:.6f}")

    print("\n分类报告:")
    print(classification_report(
        y_true, y_pred,
        labels=[0, 1, 2],
        target_names=["无活性", "低活性", "中高活性"],
        digits=4,
        zero_division=0
    ))

    print("MCC:", matthews_corrcoef(y_true, y_pred))
    print("Cohen Kappa:", cohen_kappa_score(y_true, y_pred))

    cm = confusion_matrix(
        y_true, y_pred, labels=[0, 1, 2]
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

    # loader不shuffle，保证预测概率顺序与data一致
    all_probs = []
    model.eval()

    with torch.no_grad():
        for esm, mol, conc, _ in loader:
            esm = esm.to(DEVICE)
            mol = mol.to(DEVICE)
            conc = conc.to(DEVICE)

            logits = model(esm, mol, conc)
            probs = torch.softmax(logits, dim=1)
            all_probs.append(probs.cpu().numpy())

    probs = np.concatenate(all_probs, axis=0)

    result = data[
        [ID_COL, ENZYME_COL, SUBSTRATE_COL,
         LABEL_COL, ENZ_CONC_COL]
    ].copy()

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


train_metrics = evaluate_and_save(
    model, train_loader, df_train, "Train"
)

val_metrics = evaluate_and_save(
    model, val_loader, df_val, "Val"
)

test_metrics = evaluate_and_save(
    model, test_loader, df_test, "Test"
)


# ============================================================
# 18. 保存训练历史
# ============================================================
history_df = pd.DataFrame(history)
history_df.to_csv(
    os.path.join(OUTPUT_DIR, "training_history.csv"),
    index=False,
    encoding="utf-8-sig"
)

plt.figure(figsize=(8, 5))
plt.plot(history_df["epoch"], history_df["train_loss"], label="Train")
plt.plot(history_df["epoch"], history_df["val_loss"], label="Val")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.tight_layout()
plt.savefig(
    os.path.join(OUTPUT_DIR, "loss_curve.png"), dpi=300
)
plt.close()

plt.figure(figsize=(8, 5))
plt.plot(
    history_df["epoch"],
    history_df["train_macro_f1"],
    label="Train"
)
plt.plot(
    history_df["epoch"],
    history_df["val_macro_f1"],
    label="Val"
)
plt.xlabel("Epoch")
plt.ylabel("Macro-F1")
plt.legend()
plt.tight_layout()
plt.savefig(
    os.path.join(OUTPUT_DIR, "macro_f1_curve.png"), dpi=300
)
plt.close()

print("\n========== 训练完成 ==========")
print("最佳权重:", best_model_path)
print("结果目录:", OUTPUT_DIR)
