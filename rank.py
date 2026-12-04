
# -*- coding: utf-8 -*-
import os, json, pickle, random, copy
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, precision_recall_fscore_support,
                             f1_score, confusion_matrix, classification_report, roc_auc_score,
                             average_precision_score)

# ======================== 配置 ========================
BASE_DIR = "/data/caoying/softwares/酶R2/enzyme_交接20260609/微调/测试/data"
CSV_PATH = os.path.join(BASE_DIR, "你的Activity数据.csv")
ESM_DIR = os.path.join(BASE_DIR, "ESM_memmap")
MOL_PKL = os.path.join(BASE_DIR, "SM96_std.pkl")

SPLIT_DIR = os.path.join(BASE_DIR, "你的划分文件夹")
TRAIN_TXT = os.path.join(SPLIT_DIR, "train.txt")
VAL_TXT = os.path.join(SPLIT_DIR, "val.txt")
TEST_TXT = os.path.join(SPLIT_DIR, "test.txt")

OUT_DIR = os.path.join(BASE_DIR, "Activity_4class_result")
os.makedirs(OUT_DIR, exist_ok=True)

ID_COL, ENZYME_COL, SMILES_COL, LABEL_COL = "idx", "Name", "SM", "Activity"
SEED, BATCH_SIZE, NUM_WORKERS = 123, 64, 4
EPOCHS, LR, WEIGHT_DECAY = 200, 1e-4, 1e-3
DROPOUT, PATIENCE, MIN_DELTA = 0.4, 25, 1e-4
CLASS_WEIGHTS = [1.0, 1.5, 2.0, 3.0]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ======================== 随机种子 ========================
def set_seed(seed=123):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ======================== 数据读取 ========================
def read_ids(path):
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    with open(path, "r", encoding="utf-8") as f:
        return set(x.strip() for x in f if x.strip())


def activity_to_class(x):
    if x < 0:
        raise ValueError(f"发现负 Activity: {x}")
    if x < 0.03: return 0
    if x < 0.10: return 1
    if x < 0.60: return 2
    return 3


def load_splits():
    df = pd.read_csv(CSV_PATH, dtype={ID_COL: str})
    required = [ID_COL, ENZYME_COL, SMILES_COL, LABEL_COL]
    missing = [c for c in required if c not in df.columns]
    if missing: raise KeyError(f"CSV 缺少列: {missing}; 当前列: {list(df.columns)}")

    df[ID_COL] = df[ID_COL].astype(str).str.strip()
    df[ENZYME_COL] = df[ENZYME_COL].astype(str).str.strip()
    df[SMILES_COL] = df[SMILES_COL].astype(str).str.strip()
    df[LABEL_COL] = pd.to_numeric(df[LABEL_COL], errors="coerce")
    df = df.dropna(subset=required).copy()
    df = df.drop_duplicates(subset=[ID_COL], keep="first").copy()

    train_ids, val_ids, test_ids = read_ids(TRAIN_TXT), read_ids(VAL_TXT), read_ids(TEST_TXT)
    if train_ids & val_ids or train_ids & test_ids or val_ids & test_ids:
        raise ValueError("三个 idx 文件之间存在重复 ID")

    all_ids = train_ids | val_ids | test_ids
    missing_ids = all_ids - set(df[ID_COL])
    if missing_ids: raise ValueError(f"划分文件中有 {len(missing_ids)} 个 idx 不在 CSV 中，示例：{list(missing_ids)[:10]}")

    train_df = df[df[ID_COL].isin(train_ids)].copy()
    val_df = df[df[ID_COL].isin(val_ids)].copy()
    test_df = df[df[ID_COL].isin(test_ids)].copy()

    if min(len(train_df), len(val_df), len(test_df)) == 0:
        raise ValueError("至少一个数据集为空，请检查 idx 文件和 CSV")

    # 检查酶是否跨集合泄漏
    groups = [set(x[ENZYME_COL]) for x in (train_df, val_df, test_df)]
    if groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2]:
        raise ValueError("检测到同一 Name 出现在不同数据集，存在酶级数据泄漏")

    for name, d in [("Train", train_df), ("Val", val_df), ("Test", test_df)]:
        d["label"] = d[LABEL_COL].map(activity_to_class).astype(int)
        counts = d["label"].value_counts().reindex(range(4), fill_value=0)
        print(f"{name}: n={len(d)}, enzymes={d[ENZYME_COL].nunique()}, class counts={counts.tolist()}")
    return train_df, val_df, test_df


# ======================== ESM 和 MolFormer ========================
def load_esm():
    emb = np.load(os.path.join(ESM_DIR, "emb.npy"), mmap_mode="r")
    mask = np.load(os.path.join(ESM_DIR, "mask.npy"), mmap_mode="r")
    with open(os.path.join(ESM_DIR, "names.json"), "r", encoding="utf-8") as f:
        names = json.load(f)

    if emb.ndim != 3 or emb.shape[1:] != (400, 1280):
        raise ValueError(f"emb.npy 预期形状为 [N,400,1280]，实际 {emb.shape}")
    if mask.shape != emb.shape[:2]: raise ValueError(f"mask.npy 形状不正确：{mask.shape}")
    if len(names) != emb.shape[0]: raise ValueError("names.json 数量与 emb.npy 第一维不一致")
    if len(set(map(str, names))) != len(names): raise ValueError("names.json 存在重复名称")

    name_to_idx = {str(name).strip(): i for i, name in enumerate(names)}
    print(f"ESM loaded: {emb.shape}, mask={mask.shape}, enzymes={len(names)}")
    return emb, mask, name_to_idx


def load_mol():
    with open(MOL_PKL, "rb") as f:
        mol_dict = pickle.load(f)
    print(f"MolFormer entries: {len(mol_dict)}")
    return mol_dict


def get_mol_feature(mol_dict, smiles):
    if smiles not in mol_dict:
        raise KeyError(f"MolFormer 中找不到 SMILES: {smiles}")
    item = mol_dict[smiles]
    if isinstance(item, dict):
        item = item.get("emb", item.get("embedding", item.get("features")))
    if item is None: raise ValueError(f"MolFormer 特征为空: {smiles}")
    return np.asarray(item, dtype=np.float32).reshape(-1)


# ======================== Dataset ========================
class ActivityDataset(Dataset):
    def __init__(self, df, esm_emb, esm_mask, name_to_idx, mol_dict):
        self.df = df.reset_index(drop=True)
        self.emb, self.mask = esm_emb, esm_mask
        self.name_to_idx, self.mol_dict = name_to_idx, mol_dict
        self.names = self.df[ENZYME_COL].astype(str).str.strip().tolist()
        self.smiles = self.df[SMILES_COL].astype(str).str.strip().tolist()
        self.labels = self.df["label"].to_numpy(dtype=np.int64)

        # 先检查特征覆盖，避免训练到一半才报错
        missing_esm = sorted(set(self.names) - set(name_to_idx))
        missing_mol = sorted(set(self.smiles) - set(mol_dict))
        if missing_esm: raise KeyError(f"缺失 ESM 的酶 {len(missing_esm)} 个，示例：{missing_esm[:5]}")
        if missing_mol: raise KeyError(f"缺失 MolFormer 的 SMILES {len(missing_mol)} 个，示例：{missing_mol[:5]}")

    def __len__(self): return len(self.df)

    def __getitem__(self, i):
        ei = self.name_to_idx[self.names[i]]
        emb = torch.from_numpy(np.array(self.emb[ei], dtype=np.float32))
        # 假设 mask=1 表示有效氨基酸，mask=0 表示 padding
        mask = torch.from_numpy(np.array(self.mask[ei], dtype=np.uint8)).bool()
        mol = torch.from_numpy(get_mol_feature(self.mol_dict, self.smiles[i]))
        label = torch.tensor(self.labels[i], dtype=torch.long)
        return emb, mask, mol, label


def collate_fn(batch):
    embs, masks, mols, labels = zip(*batch)
    return torch.stack(embs), torch.stack(masks), torch.stack(mols), torch.stack(labels)


# ======================== 模型 ========================
class ActivityClassifier(nn.Module):
    def __init__(self, esm_dim=1280, mol_dim=768, dropout=0.4):
        super().__init__()
        self.esm_proj = nn.Sequential(nn.Linear(esm_dim, 512), nn.LayerNorm(512), nn.GELU(),
                                      nn.Dropout(dropout), nn.Linear(512, 256), nn.LayerNorm(256), nn.GELU())
        self.mol_proj = nn.Sequential(nn.Linear(mol_dim, 512), nn.LayerNorm(512), nn.GELU(),
                                      nn.Dropout(dropout), nn.Linear(512, 256), nn.LayerNorm(256), nn.GELU())
        layer = nn.TransformerEncoderLayer(d_model=256, nhead=8, dim_feedforward=512,
                                           dropout=dropout, batch_first=True, norm_first=True)
        self.esm_encoder = nn.TransformerEncoder(layer, num_layers=2, enable_nested_tensor=False)
        self.fusion = nn.Sequential(nn.Linear(512, 256), nn.LayerNorm(256), nn.GELU(),
                                    nn.Dropout(dropout), nn.Linear(256, 128), nn.LayerNorm(128),
                                    nn.GELU(), nn.Dropout(dropout), nn.Linear(128, 4))

    def forward(self, esm, mask, mol):
        x = self.esm_encoder(self.esm_proj(esm), src_key_padding_mask=~mask)
        m = mask.unsqueeze(-1).to(x.dtype)
        esm_pool = (x * m).sum(dim=1) / m.sum(dim=1).clamp_min(1.0)
        mol = self.mol_proj(mol)
        return self.fusion(torch.cat([esm_pool, mol], dim=-1))


# ======================== 训练和评价 ========================
def evaluate(model, loader, criterion=None):
    model.eval()
    ys, probs, losses = [], [], []
    with torch.no_grad():
        for esm, mask, mol, y in loader:
            esm, mask, mol, y = esm.to(DEVICE), mask.to(DEVICE), mol.to(DEVICE), y.to(DEVICE)
            logits = model(esm, mask, mol)
            if criterion is not None: losses.append(criterion(logits, y).item())
            probs.append(torch.softmax(logits, dim=1).cpu().numpy())
            ys.append(y.cpu().numpy())
    y_true, y_prob = np.concatenate(ys), np.concatenate(probs)
    y_pred = y_prob.argmax(axis=1)
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=[0,1,2,3], zero_division=0)
    result = {"loss": float(np.mean(losses)) if losses else np.nan,
              "accuracy": accuracy_score(y_true, y_pred),
              "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
              "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
              "weighted_f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
              "precision": p, "recall": r, "f1": f}
    try:
        result["high_auc"] = roc_auc_score((y_true == 3).astype(int), y_prob[:, 3])
        result["high_ap"] = average_precision_score((y_true == 3).astype(int), y_prob[:, 3])
    except ValueError:
        result["high_auc"], result["high_ap"] = np.nan, np.nan
    result.update({"y_true": y_true, "y_pred": y_pred, "probs": y_prob})
    return result


def train_model(model, train_loader, val_loader):
    weights = torch.tensor(CLASS_WEIGHTS, dtype=torch.float32, device=DEVICE)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=6, min_lr=1e-6)
    best_f1, best_epoch, bad_epochs = -1.0, 0, 0
    best_path = os.path.join(OUT_DIR, "best_model_4class.pth")
    history = []

    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_losses = []
        for esm, mask, mol, y in train_loader:
            esm, mask, mol, y = esm.to(DEVICE), mask.to(DEVICE), mol.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad(set_to_none=True)
            logits = model(esm, mask, mol)
            loss = criterion(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_losses.append(loss.item())

        val = evaluate(model, val_loader, criterion)
        scheduler.step(val["macro_f1"])
        lr_now = optimizer.param_groups[0]["lr"]
        print(f"Epoch {epoch:03d} | TrainLoss={np.mean(train_losses):.4f} | ValLoss={val['loss']:.4f} | "
              f"Val Acc={val['accuracy']:.4f} | BalAcc={val['balanced_accuracy']:.4f} | "
              f"MacroF1={val['macro_f1']:.4f} | HighAP={val['high_ap']:.4f} | HighAUC={val['high_auc']:.4f} | LR={lr_now:.2e}")

        history.append({"epoch": epoch, "train_loss": np.mean(train_losses), "val_loss": val["loss"],
                        "val_accuracy": val["accuracy"], "val_balanced_accuracy": val["balanced_accuracy"],
                        "val_macro_f1": val["macro_f1"], "val_weighted_f1": val["weighted_f1"],
                        "val_high_ap": val["high_ap"], "val_high_auc": val["high_auc"]})

        if val["macro_f1"] > best_f1 + MIN_DELTA:
            best_f1, best_epoch, bad_epochs = val["macro_f1"], epoch, 0
            torch.save({"model_state_dict": model.state_dict(), "epoch": epoch,
                        "val_macro_f1": best_f1, "class_weights": CLASS_WEIGHTS}, best_path)
        else:
            bad_epochs += 1
            if bad_epochs >= PATIENCE:
                print(f"Early stopping at epoch {epoch}; best epoch={best_epoch}")
                break

    pd.DataFrame(history).to_csv(os.path.join(OUT_DIR, "training_history.csv"), index=False)
    print(f"Best model: {best_path}, epoch={best_epoch}, val Macro-F1={best_f1:.4f}")
    return best_path


def save_test_results(metrics, test_df):
    y, pred, prob = metrics["y_true"], metrics["y_pred"], metrics["probs"]
    print("\n========== FINAL TEST ==========")
    print(f"Accuracy={metrics['accuracy']:.4f} | Balanced Accuracy={metrics['balanced_accuracy']:.4f}")
    print(f"Macro-F1={metrics['macro_f1']:.4f} | Weighted-F1={metrics['weighted_f1']:.4f}")
    print(f"Class 3 AUC={metrics['high_auc']:.4f} | Class 3 AP={metrics['high_ap']:.4f}")
    print("\nPer-class metrics:")
    for i in range(4):
        print(f"Class {i}: Precision={metrics['precision'][i]:.4f}, Recall={metrics['recall'][i]:.4f}, F1={metrics['f1'][i]:.4f}")
    print("\nClassification report:\n", classification_report(y, pred, labels=[0,1,2,3], target_names=["<0.03","0.03-0.1","0.1-0.6",">=0.6"], zero_division=0))
    cm = confusion_matrix(y, pred, labels=[0,1,2,3])
    pd.DataFrame(cm, index=["true_0","true_1","true_2","true_3"], columns=["pred_0","pred_1","pred_2","pred_3"]).to_csv(os.path.join(OUT_DIR, "test_confusion_matrix.csv"))

    out = test_df[[ID_COL, ENZYME_COL, SMILES_COL, LABEL_COL]].reset_index(drop=True).copy()
    out["true_class"] = y
    out["pred_class"] = pred
    for i in range(4): out[f"prob_class_{i}"] = prob[:, i]
    out.to_csv(os.path.join(OUT_DIR, "test_predictions_4class.csv"), index=False)

    # Top100: 按预测为高活性 Class 3 的概率排序
    top_n = min(100, len(out))
    top_idx = np.argsort(-prob[:, 3])[:top_n]
    top_true = (y[top_idx] == 3)
    print(f"\nTop{top_n}: true high-activity={top_true.sum()}, precision={top_true.mean():.4f}, "
          f"recall={top_true.sum() / max((y == 3).sum(), 1):.4f}")
    out.iloc[top_idx].to_csv(os.path.join(OUT_DIR, "test_top100_by_high_probability.csv"), index=False)


# ======================== 主程序 ========================
def main():
    set_seed(SEED)
    print("Device:", DEVICE)

    for p in [CSV_PATH, MOL_PKL, TRAIN_TXT, VAL_TXT, TEST_TXT,
              os.path.join(ESM_DIR, "emb.npy"), os.path.join(ESM_DIR, "mask.npy"),
              os.path.join(ESM_DIR, "names.json")]:
        if not os.path.isfile(p): raise FileNotFoundError(p)

    train_df, val_df, test_df = load_splits()
    esm_emb, esm_mask, name_to_idx = load_esm()
    mol_dict = load_mol()

    train_set = ActivityDataset(train_df, esm_emb, esm_mask, name_to_idx, mol_dict)
    val_set = ActivityDataset(val_df, esm_emb, esm_mask, name_to_idx, mol_dict)
    test_set = ActivityDataset(test_df, esm_emb, esm_mask, name_to_idx, mol_dict)

    # 检测 MolFormer 维度
    mol_dim = len(get_mol_feature(mol_dict, train_df.iloc[0][SMILES_COL]))
    print(f"Feature dimensions: ESM=1280, MolFormer={mol_dim}")

    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS,
                              pin_memory=(DEVICE.type == "cuda"), collate_fn=collate_fn, drop_last=False)
    val_loader = DataLoader(val_set, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS,
                            pin_memory=(DEVICE.type == "cuda"), collate_fn=collate_fn)
    test_loader = DataLoader(test_set, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS,
                             pin_memory=(DEVICE.type == "cuda"), collate_fn=collate_fn)

    model = ActivityClassifier(esm_dim=1280, mol_dim=mol_dim, dropout=DROPOUT).to(DEVICE)
    print(model)
    best_path = train_model(model, train_loader, val_loader)

    checkpoint = torch.load(best_path, map_location=DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_metrics = evaluate(model, test_loader)
    save_test_results(test_metrics, test_df)
    print(f"\nAll results saved to: {OUT_DIR}")


if __name__ == "__main__":
    main()
