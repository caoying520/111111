
# -*- coding: utf-8 -*-
import os, json, pickle, random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
    precision_score, recall_score, roc_auc_score, average_precision_score,
    confusion_matrix, classification_report)

# ==================== 1. 配置 ====================
BASE_DIR = "/data/caoying/softwares/酶R2/enzyme_交接20260609/微调/测试/data"
CSV_PATH = os.path.join(BASE_DIR, "你的Activity数据.csv")
ESM_DIR = os.path.join(BASE_DIR, "ESM_memmap")
MOL_PKL = os.path.join(BASE_DIR, "SM96_std.pkl")
SPLIT_DIR = os.path.join(BASE_DIR, "你的划分文件夹")
TRAIN_TXT = os.path.join(SPLIT_DIR, "train.txt")
VAL_TXT = os.path.join(SPLIT_DIR, "val.txt")
TEST_TXT = os.path.join(SPLIT_DIR, "test.txt")
OUT_DIR = os.path.join(BASE_DIR, "Activity_4class_cross_dualconc")
os.makedirs(OUT_DIR, exist_ok=True)

# CSV列名：按你的实际表头修改
ID_COL = "idx"
ENZYME_COL = "Name"
SMILES_COL = "SM"
LABEL_COL = "Activity"
ENZ_COL = "Enzyme Loading(nM)"
SM_COL = "SM Loading(mM)"

# 整列统一单位，不要混用
ENZ_UNIT = "nM"
SM_UNIT = "mM"

# 类别边界
CLASS_WEIGHTS = [1.0, 1.5, 2.0, 3.0]

SEED = 123
BATCH_SIZE = 64
NUM_WORKERS = 4
EPOCHS = 200
LR = 1e-4
WEIGHT_DECAY = 1e-3
DROPOUT = 0.25
PATIENCE = 25
MIN_DELTA = 1e-4
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ==================== 2. 随机种子 ====================
def seed_everything(seed=123):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

seed_everything(SEED)


# ==================== 3. 标签转换 ====================
def activity_to_class(x):
    x = float(x)
    if not np.isfinite(x) or x < 0:
        raise ValueError(f"Activity存在负值或非法值: {x}")
    if x < 0.03: return 0
    if x < 0.1: return 1
    if x < 0.6: return 2
    return 3


# ==================== 4. 浓度单位统一 ====================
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
        raise ValueError(f"{name}单位不支持: {unit}")
    values = np.asarray(values, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError(f"{name}浓度存在NaN或Inf")
    if (values <= 0).any():
        raise ValueError(f"{name}浓度必须大于0，请检查数据")
    molar = values * UNIT_TO_MOLAR[unit]
    return np.log10(molar)


# ==================== 5. 读取CSV及已有划分 ====================
def read_ids(path):
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    ids = set()
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            x = line.strip().split(",")[0].strip()
            if x and x.lower() not in {"idx", "id"}:
                ids.add(x)
    return ids

def load_data():
    df = pd.read_csv(CSV_PATH)
    required = [ID_COL, ENZYME_COL, SMILES_COL, LABEL_COL, ENZ_COL, SM_COL]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"CSV缺少列: {missing}")

    df = df.dropna(subset=required).copy()
    df[ID_COL] = df[ID_COL].astype(str).str.strip()
    df[ENZYME_COL] = df[ENZYME_COL].astype(str).str.strip()
    df[SMILES_COL] = df[SMILES_COL].astype(str).str.strip()

    for c in [LABEL_COL, ENZ_COL, SM_COL]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=[LABEL_COL, ENZ_COL, SM_COL]).copy()

    if df[ID_COL].duplicated().any():
        raise ValueError("CSV的idx存在重复，请先检查数据。")

    df["class"] = df[LABEL_COL].apply(activity_to_class).astype(int)
    df["enz_logM"] = concentration_to_log_molar(df[ENZ_COL], ENZ_UNIT, "酶")
    df["sm_logM"] = concentration_to_log_molar(df[SM_COL], SM_UNIT, "底物")
    df = df.reset_index(drop=True)

    idx_map = dict(zip(df[ID_COL], df.index))
    train_ids, val_ids, test_ids = map(
        read_ids, [TRAIN_TXT, VAL_TXT, TEST_TXT]
    )

    if train_ids & val_ids or train_ids & test_ids or val_ids & test_ids:
        raise ValueError("train/val/test的idx文件存在交集")

    def select(ids, name):
        unknown = ids - set(idx_map)
        if unknown:
            raise ValueError(f"{name}有idx无法匹配CSV，例如: {list(unknown)[:5]}")
        out = df.iloc[[idx_map[x] for x in ids]].copy().reset_index(drop=True)
        if len(out) == 0:
            raise ValueError(f"{name}数据集为空")
        print(f"{name}: {len(out)}条，类别分布={out['class'].value_counts().sort_index().to_dict()}")
        return out

    train_df = select(train_ids, "Train")
    val_df = select(val_ids, "Val")
    test_df = select(test_ids, "Test")

    # 如果你的划分按酶分组，必须确保三个集合没有相同酶
    tr = set(train_df[ENZYME_COL])
    va = set(val_df[ENZYME_COL])
    te = set(test_df[ENZYME_COL])
    if tr & va or tr & te or va & te:
        raise ValueError("train/val/test之间存在相同Name，检查是否发生酶泄漏")

    return train_df, val_df, test_df


# ==================== 6. 只使用训练集计算浓度统计 ====================
def get_conc_stats(train_df):
    enz_mean = float(train_df["enz_logM"].mean())
    enz_std = max(float(train_df["enz_logM"].std()), 1e-8)
    sm_mean = float(train_df["sm_logM"].mean())
    sm_std = max(float(train_df["sm_logM"].std()), 1e-8)

    stats = {
        "enz_mean": enz_mean, "enz_std": enz_std,
        "sm_mean": sm_mean, "sm_std": sm_std,
        "enz_unit": ENZ_UNIT, "sm_unit": SM_UNIT
    }
    print("\n浓度标准化统计（仅训练集）:")
    print(f"Enzyme log10(M): mean={enz_mean:.6f}, std={enz_std:.6f}")
    print(f"Substrate log10(M): mean={sm_mean:.6f}, std={sm_std:.6f}")
    with open(os.path.join(OUT_DIR, "concentration_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    return stats


# ==================== 7. 读取ESM2 ====================
def load_esm():
    emb = np.load(os.path.join(ESM_DIR, "emb.npy"), mmap_mode="r")
    mask = np.load(os.path.join(ESM_DIR, "mask.npy"), mmap_mode="r")
    with open(os.path.join(ESM_DIR, "names.json"), "r", encoding="utf-8") as f:
        names = json.load(f)

    if emb.ndim != 3 or emb.shape[1:] != (400, 1280):
        raise ValueError(f"ESM emb形状错误: {emb.shape}")
    if mask.shape != emb.shape[:2] or len(names) != len(emb):
        raise ValueError("ESM emb、mask、names数量或形状不匹配")

    name_map = {str(n).strip(): i for i, n in enumerate(names)}
    if len(name_map) != len(names):
        raise ValueError("ESM names.json存在重复酶名称")

    print("ESM特征:", emb.shape)
    return emb, mask, name_map


# ==================== 8. 读取MolFormer ====================
def load_mol():
    with open(MOL_PKL, "rb") as f:
        data = pickle.load(f)
    if not isinstance(data, dict):
        raise TypeError("MolFormer PKL需要是以SMILES为键的dict")

    def extract(v):
        if isinstance(v, dict):
            for k in ["emb", "embedding", "features"]:
                if k in v:
                    v = v[k]
                    break
            else:
                raise ValueError("MolFormer特征字典中没有emb/embedding/features")
        arr = np.asarray(v, dtype=np.float32).reshape(-1)
        if not np.isfinite(arr).all():
            raise ValueError("MolFormer特征包含NaN或Inf")
        return arr

    mol_map = {str(k).strip(): extract(v) for k, v in data.items()}
    dims = {len(v) for v in mol_map.values()}
    if len(dims) != 1:
        raise ValueError(f"MolFormer特征维度不一致: {dims}")
    mol_dim = dims.pop()
    print(f"MolFormer特征: {len(mol_map)}条，维度={mol_dim}")
    return mol_map, mol_dim


# ==================== 9. Dataset ====================
class ActivityDataset(Dataset):
    def __init__(self, df, esm, esm_mask, name_map, mol_map, stats):
        self.df = df.reset_index(drop=True)
        self.esm, self.esm_mask = esm, esm_mask
        self.name_map, self.mol_map = name_map, mol_map
        self.stats = stats

        missing_esm = set(self.df[ENZYME_COL]) - set(name_map)
        missing_mol = set(self.df[SMILES_COL]) - set(mol_map)
        if missing_esm:
            raise ValueError(f"ESM缺少酶: {list(missing_esm)[:5]}")
        if missing_mol:
            raise ValueError(f"MolFormer缺少SMILES: {list(missing_mol)[:5]}")

        self.esm_ids = self.df[ENZYME_COL].map(name_map).to_numpy()
        self.mol_features = [mol_map[s] for s in self.df[SMILES_COL]]
        self.enz = self.df["enz_logM"].to_numpy(np.float32)
        self.sm = self.df["sm_logM"].to_numpy(np.float32)
        self.labels = self.df["class"].to_numpy(np.int64)

        if any(not np.asarray(esm_mask[i]).any() for i in self.esm_ids):
            raise ValueError("存在全零ESM mask")

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        eid = self.esm_ids[idx]
        esm = np.array(self.esm[eid], dtype=np.float32, copy=True)
        mask = np.array(self.esm_mask[eid], dtype=np.uint8, copy=True)

        enz = (self.enz[idx] - self.stats["enz_mean"]) / self.stats["enz_std"]
        sm = (self.sm[idx] - self.stats["sm_mean"]) / self.stats["sm_std"]

        mol = self.mol_features[idx]
        return (
            torch.from_numpy(esm),
            torch.from_numpy(mask.astype(bool)),
            torch.from_numpy(mol.copy()),
            torch.tensor([sm], dtype=torch.float32),
            torch.tensor([enz], dtype=torch.float32),
            torch.tensor(self.labels[idx], dtype=torch.long)
        )


# ==================== 10. 显式酶-底物交叉融合 ====================
class CrossFusion(nn.Module):
    def __init__(self, dim=256, dropout=0.25):
        super().__init__()
        self.gate = nn.Sequential(nn.Linear(dim*2, dim), nn.Sigmoid())
        self.interaction = nn.Sequential(
            nn.Linear(dim*4, 512), nn.LayerNorm(512), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(512, 256),
            nn.LayerNorm(256), nn.GELU()
        )

    def forward(self, e, m):
        g = self.gate(torch.cat([e, m], dim=-1))
        e1 = e * g
        m1 = m * (1.0 - g)
        x = torch.cat([e1, m1, e1*m1, torch.abs(e1-m1)], dim=-1)
        return self.interaction(x)


# ==================== 11. 双浓度条件门控模型 ====================
class ActivityClassifierDualConc(nn.Module):
    def __init__(self, esm_dim=1280, mol_dim=768, dropout=0.25):
        super().__init__()

        self.esm_proj = nn.Sequential(
            nn.Linear(esm_dim, 512), nn.LayerNorm(512), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(512, 256), nn.LayerNorm(256)
        )
        layer = nn.TransformerEncoderLayer(
            d_model=256, nhead=8, dim_feedforward=512,
            dropout=dropout, batch_first=True, norm_first=True,
            activation="gelu"
        )
        self.esm_encoder = nn.TransformerEncoder(
            layer, num_layers=2, enable_nested_tensor=False
        )

        self.mol_proj = nn.Sequential(
            nn.Linear(mol_dim, 512), nn.LayerNorm(512), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(512, 256), nn.LayerNorm(256)
        )

        # 独立的酶浓度和底物浓度分支
        self.enz_proj = nn.Sequential(
            nn.Linear(1, 32), nn.LayerNorm(32), nn.GELU(),
            nn.Linear(32, 64), nn.GELU()
        )
        self.sm_proj = nn.Sequential(
            nn.Linear(1, 32), nn.LayerNorm(32), nn.GELU(),
            nn.Linear(32, 64), nn.GELU()
        )

        # 浓度分别调节对应结构特征
        self.enz_gate = nn.Sequential(nn.Linear(64, 256), nn.Sigmoid())
        self.sm_gate = nn.Sequential(nn.Linear(64, 256), nn.Sigmoid())

        self.cross_fusion = CrossFusion(256, dropout)

        # 256维交互 + 64维酶浓度 + 64维底物浓度
        self.fc1 = nn.Linear(384, 256)
        self.norm1 = nn.LayerNorm(256)
        self.fc2 = nn.Linear(256, 256)
        self.norm2 = nn.LayerNorm(256)
        self.fc3 = nn.Linear(256, 128)
        self.norm3 = nn.LayerNorm(128)
        self.dropout = nn.Dropout(dropout)
        self.out = nn.Linear(128, 4)

    def forward(self, esm, mask, mol, sm, enz):
        x = self.esm_proj(esm)
        x = self.esm_encoder(x, src_key_padding_mask=~mask)
        mf = mask.unsqueeze(-1).to(x.dtype)
        e = (x * mf).sum(1) / mf.sum(1).clamp_min(1.0)
        m = self.mol_proj(mol)

        enz_feat = self.enz_proj(enz)
        sm_feat = self.sm_proj(sm)

        e_cond = e * (1.0 + self.enz_gate(enz_feat))
        m_cond = m * (1.0 + self.sm_gate(sm_feat))

        cross = self.cross_fusion(e_cond, m_cond)
        x = torch.cat([cross, enz_feat, sm_feat], dim=-1)

        x = F.gelu(self.norm1(self.fc1(x)))
        residual = x
        x = self.dropout(F.gelu(self.norm2(self.fc2(x)))) + residual
        x = F.gelu(self.norm3(self.fc3(x)))
        return self.out(x)


# ==================== 12. 训练和评价 ====================
def move_batch(batch):
    return [x.to(DEVICE, non_blocking=True) for x in batch]

def metrics(y, probs):
    pred = probs.argmax(1)
    y3 = (y == 3).astype(int)
    return {
        "accuracy": accuracy_score(y, pred),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "macro_f1": f1_score(y, pred, average="macro", zero_division=0),
        "weighted_f1": f1_score(y, pred, average="weighted", zero_division=0),
        "macro_precision": precision_score(y, pred, average="macro", zero_division=0),
        "macro_recall": recall_score(y, pred, average="macro", zero_division=0),
        "class3_precision": precision_score(y, pred, labels=[3], average="macro", zero_division=0),
        "class3_recall": recall_score(y, pred, labels=[3], average="macro", zero_division=0),
        "class3_f1": f1_score(y, pred, labels=[3], average="macro", zero_division=0),
        "class3_auc": roc_auc_score(y3, probs[:, 3]) if len(np.unique(y3)) == 2 else np.nan,
        "class3_ap": average_precision_score(y3, probs[:, 3]) if len(np.unique(y3)) == 2 else np.nan
    }

def train_one_epoch(model, loader, criterion, optimizer):
    model.train()
    total_loss, total_n = 0.0, 0
    for batch in loader:
        esm, mask, mol, sm, enz, y = move_batch(batch)
        optimizer.zero_grad(set_to_none=True)
        logits = model(esm, mask, mol, sm, enz)
        loss = criterion(logits, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item() * len(y)
        total_n += len(y)
    return total_loss / max(total_n, 1)

@torch.no_grad()
def evaluate(model, loader, criterion=None):
    model.eval()
    total_loss, total_n = 0.0, 0
    ys, ps = [], []
    for batch in loader:
        esm, mask, mol, sm, enz, y = move_batch(batch)
        logits = model(esm, mask, mol, sm, enz)
        if criterion is not None:
            total_loss += criterion(logits, y).item() * len(y)
        total_n += len(y)
        ys.append(y.cpu().numpy())
        ps.append(torch.softmax(logits, dim=1).cpu().numpy())
    y = np.concatenate(ys)
    probs = np.concatenate(ps)
    result = metrics(y, probs)
    result["loss"] = total_loss / max(total_n, 1) if criterion is not None else np.nan
    return result, y, probs


# ==================== 13. 测试结果 ====================
def save_test_results(df, y, probs):
    pred = probs.argmax(1)
    out = df.copy()
    out["True_Class"] = y
    out["Pred_Class"] = pred
    for i in range(4):
        out[f"Prob_Class_{i}"] = probs[:, i]
    out["Class3_Probability"] = probs[:, 3]
    out.to_csv(os.path.join(OUT_DIR, "test_predictions.csv"), index=False)

    cm = confusion_matrix(y, pred, labels=[0, 1, 2, 3])
    pd.DataFrame(cm, index=["True_0", "True_1", "True_2", "True_3"],
                 columns=["Pred_0", "Pred_1", "Pred_2", "Pred_3"]).to_csv(
                     os.path.join(OUT_DIR, "test_confusion_matrix.csv"))

    print("\n========== TEST REPORT ==========")
    print(classification_report(y, pred, labels=[0, 1, 2, 3],
          target_names=["Class0", "Class1", "Class2", "Class3"],
          zero_division=0))
    print("Confusion Matrix:\n", cm)
    print("Metrics:", metrics(y, probs))

    top_idx = np.argsort(-probs[:, 3])[:min(100, len(y))]
    top = out.iloc[top_idx].copy()
    top.to_csv(os.path.join(OUT_DIR, "test_top100_class3.csv"), index=False)
    hit = int((y[top_idx] == 3).sum())
    total_high = int((y == 3).sum())
    print(f"Top100 Class3命中数: {hit}/{len(top_idx)}")
    print(f"Top100命中率: {hit/max(len(top_idx),1):.4f}")
    print(f"Top100召回率: {hit/max(total_high,1):.4f}")


# ==================== 14. 主程序 ====================
def main():
    print("Device:", DEVICE)
    train_df, val_df, test_df = load_data()
    esm, esm_mask, name_map = load_esm()
    mol_map, mol_dim = load_mol()
    stats = get_conc_stats(train_df)

    train_set = ActivityDataset(train_df, esm, esm_mask, name_map, mol_map, stats)
    val_set = ActivityDataset(val_df, esm, esm_mask, name_map, mol_map, stats)
    test_set = ActivityDataset(test_df, esm, esm_mask, name_map, mol_map, stats)

    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=NUM_WORKERS, pin_memory=True, drop_last=False)
    val_loader = DataLoader(val_set, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=True)
    test_loader = DataLoader(test_set, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=True)

    model = ActivityClassifierDualConc(mol_dim=mol_dim, dropout=DROPOUT).to(DEVICE)
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(CLASS_WEIGHTS, dtype=torch.float32, device=DEVICE)
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=7, min_lr=1e-6
    )

    best_score, best_epoch, wait = -1.0, 0, 0
    best_path = os.path.join(OUT_DIR, "best_model_dual_conc.pth")
    history = []

    for epoch in range(1, EPOCHS + 1):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer)
        val_metrics, _, _ = evaluate(model, val_loader, criterion)
        scheduler.step(val_metrics["macro_f1"])
        lr_now = optimizer.param_groups[0]["lr"]

        row = {"epoch": epoch, "train_loss": train_loss, "lr": lr_now}
        row.update({f"val_{k}": v for k, v in val_metrics.items()})
        history.append(row)

        print(f"Epoch {epoch:03d}/{EPOCHS} | TrainLoss={train_loss:.4f} "
              f"| ValLoss={val_metrics['loss']:.4f} "
              f"| MacroF1={val_metrics['macro_f1']:.4f} "
              f"| BalAcc={val_metrics['balanced_accuracy']:.4f} "
              f"| C3_F1={val_metrics['class3_f1']:.4f} "
              f"| C3_AP={val_metrics['class3_ap']:.4f} "
              f"| C3_Recall={val_metrics['class3_recall']:.4f} "
              f"| LR={lr_now:.2e}")

        score = val_metrics["macro_f1"]
        if score > best_score + MIN_DELTA:
            best_score, best_epoch, wait = score, epoch, 0
            torch.save({
                "model": model.state_dict(),
                "epoch": epoch,
                "best_val_macro_f1": best_score,
                "mol_dim": mol_dim,
                "conc_stats": stats,
                "class_weights": CLASS_WEIGHTS,
                "enz_unit": ENZ_UNIT,
                "sm_unit": SM_UNIT
            }, best_path)
        else:
            wait += 1

        if wait >= PATIENCE:
            print(f"Early stopping: epoch={epoch}, best_epoch={best_epoch}")
            break

    pd.DataFrame(history).to_csv(
        os.path.join(OUT_DIR, "training_history.csv"), index=False
    )
    print(f"\nBest epoch={best_epoch}, best Val Macro-F1={best_score:.4f}")

    ckpt = torch.load(best_path, map_location=DEVICE)
    model.load_state_dict(ckpt["model"])
    test_metrics, y_test, probs = evaluate(model, test_loader, criterion)
    print("\nFinal Test Metrics:", test_metrics)
    save_test_results(test_df, y_test, probs)
    print("\n结果保存位置:", OUT_DIR)


if __name__ == "__main__":
    main()
