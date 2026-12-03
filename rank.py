
# -*- coding: utf-8 -*-
# ESM2特征提取：直接写入NPY，避免全部特征堆积在内存
# 输出：
# emb.npy       (N, 400, 1280), float32
# mask.npy      (N, 400), uint8
# names.json    酶名称列表

import os
import gc
import json
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModel


# ===================== 1. 参数设置 =====================

MODEL_PATH = "/data/caoying/softwares/esm2_t33_650M_UR50D"

CSV_PATH = "/data/caoying/softwares/酶R2/enzyme_交接20260609/微调/测试/data/10k_krd.csv"

OUTPUT_DIR = "/data/caoying/softwares/酶R2/enzyme_交接20260609/微调/测试/data/ESM_10k_memmap"

BATCH_SIZE = 8
MAX_LEN = 400
EMB_DIM = 1280

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ===================== 2. 加载ESM2 =====================

print("Device:", DEVICE)
print("Loading ESM2...")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_PATH,
    local_files_only=True
)

model = AutoModel.from_pretrained(
    MODEL_PATH,
    local_files_only=True
)

model.to(DEVICE)
model.eval()

for p in model.parameters():
    p.requires_grad = False


# ===================== 3. 读取CSV并检查 =====================

df = pd.read_csv(CSV_PATH)

for col in ["Name", "sequence"]:
    if col not in df.columns:
        raise ValueError(f"CSV缺少列：{col}")

if df["Name"].isna().any() or df["sequence"].isna().any():
    raise ValueError("Name或sequence存在空值，请先处理")

df["Name"] = df["Name"].astype(str).str.strip()
df["sequence"] = df["sequence"].astype(str).str.strip()

if (df["Name"] == "").any() or (df["sequence"] == "").any():
    raise ValueError("Name或sequence存在空字符串")

if df["Name"].duplicated().any():
    dup = df.loc[df["Name"].duplicated(keep=False), "Name"].unique()
    raise ValueError(
        f"Name存在重复，不能直接建立一对一映射。示例：{list(dup[:10])}"
    )

names = df["Name"].tolist()
sequences = df["sequence"].tolist()

N = len(df)

if N == 0:
    raise ValueError("CSV没有数据")

print("序列数量:", N)
print("最长序列长度:", df["sequence"].str.len().max())


# ===================== 4. 创建磁盘映射文件 =====================

os.makedirs(OUTPUT_DIR, exist_ok=True)

EMB_PATH = os.path.join(OUTPUT_DIR, "emb.npy")
MASK_PATH = os.path.join(OUTPUT_DIR, "mask.npy")
NAMES_PATH = os.path.join(OUTPUT_DIR, "names.json")

# 使用磁盘映射，不将全部特征放入内存
emb_memmap = np.lib.format.open_memmap(
    EMB_PATH,
    mode="w+",
    dtype=np.float32,
    shape=(N, MAX_LEN, EMB_DIM)
)

mask_memmap = np.lib.format.open_memmap(
    MASK_PATH,
    mode="w+",
    dtype=np.uint8,
    shape=(N, MAX_LEN)
)


# ===================== 5. 批量提取并直接写盘 =====================

print("\n开始提取ESM2特征...")

with torch.no_grad():

    for start in tqdm(range(0, N, BATCH_SIZE), desc="ESM2"):

        end = min(start + BATCH_SIZE, N)
        batch_seqs = sequences[start:end]

        tokens = tokenizer(
            batch_seqs,
            padding=True,
            truncation=False,
            return_tensors="pt"
        )

        # attention_mask保留在CPU，用于获得真实序列长度
        attention_mask = tokens["attention_mask"]

        tokens = {
            k: v.to(DEVICE)
            for k, v in tokens.items()
        }

        outputs = model(**tokens)
        hidden = outputs.last_hidden_state

        for j in range(len(batch_seqs)):

            row_idx = start + j

            # 去掉BOS和EOS，获得真实氨基酸长度
            true_len = int(attention_mask[j].sum().item()) - 2

            if true_len <= 0:
                raise ValueError(
                    f"序列异常：Name={names[row_idx]}, "
                    f"true_len={true_len}"
                )

            # 最多保留前400个氨基酸
            keep_len = min(true_len, MAX_LEN)

            # 只复制当前这一条的特征到CPU
            emb = (
                hidden[j, 1:1 + keep_len, :]
                .detach()
                .to(device="cpu", dtype=torch.float32)
                .numpy()
            )

            if emb.shape != (keep_len, EMB_DIM):
                raise ValueError(
                    f"{names[row_idx]}特征维度异常：{emb.shape}"
                )

            # 先将整行清零，再写入真实特征
            emb_memmap[row_idx] = 0.0
            emb_memmap[row_idx, :keep_len, :] = emb

            # 真实氨基酸位置为1，填充位置为0
            mask_memmap[row_idx] = 0
            mask_memmap[row_idx, :keep_len] = 1

        del outputs, hidden, tokens, attention_mask

        # 每20个batch写入一次磁盘
        if (start // BATCH_SIZE + 1) % 20 == 0:
            emb_memmap.flush()
            mask_memmap.flush()
            gc.collect()

            if DEVICE == "cuda":
                torch.cuda.empty_cache()


# ===================== 6. 保存名称映射 =====================

emb_memmap.flush()
mask_memmap.flush()

del emb_memmap, mask_memmap
gc.collect()

with open(NAMES_PATH, "w", encoding="utf-8") as f:
    json.dump(names, f, ensure_ascii=False)


# ===================== 7. 检查最终文件 =====================

emb_check = np.load(EMB_PATH, mmap_mode="r")
mask_check = np.load(MASK_PATH, mmap_mode="r")

print("\n========== ESM特征检查 ==========")
print("序列数量:", N)
print("Embedding shape:", emb_check.shape)
print("Mask shape:", mask_check.shape)
print("Embedding dtype:", emb_check.dtype)
print("Mask dtype:", mask_check.dtype)

print("第一条Embedding:", emb_check[0].shape)
print("第一条Mask真实长度:", int(mask_check[0].sum()))

print("Embedding文件大小:",
      round(os.path.getsize(EMB_PATH) / 1024**3, 2), "GiB")

print("Mask文件大小:",
      round(os.path.getsize(MASK_PATH) / 1024**2, 2), "MiB")

print("名称文件:", NAMES_PATH)
print("=================================")

del emb_check, mask_check

print("\nESM2特征提取完成！")
