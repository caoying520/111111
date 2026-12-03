
# -*- coding: utf-8 -*-
import os
import json
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModel

MODEL_PATH = "/data/caoying/softwares/esm2_t33_650M_UR50D"
CSV_PATH = "/data/caoying/softwares/酶R2/enzyme_交接20260609/微调/测试/data/10k_PDM006.csv"

OUT_DIR = "/data/caoying/softwares/酶R2/enzyme_交接20260609/微调/测试/data"
PREFIX = "10k_PDM006"

MAX_LEN = 400
EMB_DIM = 1280
BATCH_SIZE = 8

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def main():

    os.makedirs(OUT_DIR, exist_ok=True)

    df = pd.read_csv(CSV_PATH)

    assert "Name" in df.columns
    assert "sequence" in df.columns

    df = df.dropna(subset=["Name", "sequence"]).reset_index(drop=True)

    names = df["Name"].astype(str).tolist()
    seqs = (
        df["sequence"].astype(str)
        .str.replace(r"\s+", "", regex=True)
        .str.upper()
        .tolist()
    )

    if len(set(names)) != len(names):
        raise ValueError(
            "Name存在重复！请先确认每条序列是否有唯一ID，避免特征覆盖。"
        )

    print("样本数量:", len(seqs))
    print("设备:", DEVICE)

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_PATH, local_files_only=True
    )

    model = AutoModel.from_pretrained(
        MODEL_PATH, local_files_only=True
    ).to(DEVICE)

    model.eval()

    emb_path = os.path.join(
        OUT_DIR, PREFIX + "_emb.npy"
    )

    mask_path = os.path.join(
        OUT_DIR, PREFIX + "_mask.npy"
    )

    names_path = os.path.join(
        OUT_DIR, PREFIX + "_names.json"
    )

    N = len(seqs)

    # float16: 每个Embedding元素占2字节
    emb_arr = np.lib.format.open_memmap(
        emb_path,
        mode="w+",
        dtype=np.float16,
        shape=(N, MAX_LEN, EMB_DIM)
    )

    # Mask只需要0和1
    mask_arr = np.lib.format.open_memmap(
        mask_path,
        mode="w+",
        dtype=np.uint8,
        shape=(N, MAX_LEN)
    )

    with torch.inference_mode():

        for start in tqdm(range(0, N, BATCH_SIZE)):

            end = min(start + BATCH_SIZE, N)

            batch_seqs = seqs[start:end]

            tokens = tokenizer(
                batch_seqs,
                padding=True,
                truncation=True,
                max_length=MAX_LEN + 2,
                return_tensors="pt"
            )

            attention_mask = tokens["attention_mask"]

            tokens = {
                k: v.to(DEVICE)
                for k, v in tokens.items()
            }

            outputs = model(**tokens)

            hidden = outputs.last_hidden_state

            for j in range(end - start):

                # attention_mask包括BOS和EOS
                true_len = int(
                    attention_mask[j].sum().item()
                ) - 2

                true_len = max(
                    0, min(true_len, MAX_LEN)
                )

                # 只保留真实氨基酸位置
                emb = hidden[
                    j, 1:1 + true_len, :
                ]

                emb = emb.to(
                    device="cpu",
                    dtype=torch.float16
                ).numpy()

                row = start + j

                # 文件中未写入的位置初始为0
                emb_arr[row, :true_len, :] = emb
                mask_arr[row, :true_len] = 1

            del outputs, hidden, tokens

            if DEVICE == "cuda":
                torch.cuda.empty_cache()

            # 每个batch写入后刷新
            emb_arr.flush()
            mask_arr.flush()

    del emb_arr, mask_arr

    with open(names_path, "w", encoding="utf-8") as f:
        json.dump(names, f, ensure_ascii=False)

    print("\n========== 特征检查 ==========")

    check_emb = np.load(
        emb_path, mmap_mode="r"
    )

    check_mask = np.load(
        mask_path, mmap_mode="r"
    )

    print("Embedding:", check_emb.shape)
    print("Embedding dtype:", check_emb.dtype)
    print("Mask:", check_mask.shape)
    print("Mask dtype:", check_mask.dtype)
    print("样本数量:", len(names))

    print("保存完成:")
    print(emb_path)
    print(mask_path)
    print(names_path)


if __name__ == "__main__":
    main()
