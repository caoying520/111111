
# -*- coding: utf-8 -*-
# ESM2 特征提取：序列 -> Embedding -> 固定400长度 -> PKL
# 每条蛋白质特征：(400, 1280)
# Mask：(400)，真实氨基酸为1，Padding为0

import os
import gc
import torch
import pickle
import pandas as pd
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModel


class FeatureExtractorESM2(torch.nn.Module):

    def __init__(
        self,
        model_path="/data/caoying/softwares/esm2_t33_650M_UR50D",
        device="cuda"
    ):
        super().__init__()

        self.device = device

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            local_files_only=True
        )

        self.model = AutoModel.from_pretrained(
            model_path,
            local_files_only=True
        )

        self.model.to(device)
        self.model.eval()

        for p in self.model.parameters():
            p.requires_grad = False

    @torch.no_grad()
    def extract(self, seqs):
        """
        输入：不同长度的蛋白质序列
        输出：每条序列独立的 Embedding 和 Mask
        """

        seqs = [str(s).strip().upper() for s in seqs]

        if any(not s for s in seqs):
            raise ValueError("当前Batch存在空蛋白质序列，请检查CSV。")

        # 动态Padding：补齐当前Batch内最长序列
        tokens = self.tokenizer(
            seqs,
            padding=True,
            truncation=False,
            return_tensors="pt"
        )

        tokens = {
            k: v.to(self.device)
            for k, v in tokens.items()
        }

        outputs = self.model(**tokens)

        # 最后一层残基Embedding：(B, L, 1280)
        hidden = outputs.last_hidden_state

        emb_list = []
        mask_list = []

        for j in range(len(seqs)):

            # attention_mask包含BOS和EOS
            true_len = int(
                tokens["attention_mask"][j].sum().item()
            ) - 2

            if true_len <= 0:
                raise ValueError(
                    f"第{j}条序列没有有效氨基酸：{seqs[j]}"
                )

            # 去掉BOS和EOS，只保留真实氨基酸
            emb = hidden[
                j, 1:1 + true_len, :
            ].detach().cpu().float()

            mask = torch.ones(
                true_len,
                dtype=torch.long
            )

            emb_list.append(emb)
            mask_list.append(mask)

        return emb_list, mask_list


def pad_to_max_len(emb, mask, max_len=400):
    """
    emb: (L, 1280)
    mask: (L)

    最终输出：
    emb: (400, 1280)
    mask: (400)
    """

    L, d = emb.shape

    if L >= max_len:
        return emb[:max_len], mask[:max_len]

    pad_len = max_len - L

    pad_emb = torch.zeros(
        pad_len,
        d,
        dtype=torch.float32
    )

    pad_mask = torch.zeros(
        pad_len,
        dtype=torch.long
    )

    padded_emb = torch.cat(
        [emb, pad_emb],
        dim=0
    )

    padded_mask = torch.cat(
        [mask, pad_mask],
        dim=0
    )

    return padded_emb, padded_mask


def main():

    # ===================== 路径设置 =====================

    MODEL_PATH = "/data/caoying/softwares/esm2_t33_650M_UR50D"

    CSV_PATH = "/data/caoying/softwares/酶R2/enzyme_交接20260609/微调/测试/data/10k_PDM006.csv"

    SAVE_PATH = "/data/caoying/softwares/酶R2/enzyme_交接20260609/微调/测试/data/10k_PDM006.pkl"

    # ===================== 参数设置 =====================

    BATCH_SIZE = 8
    MAX_LEN = 400

    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("Device:", device)

    # ===================== 读取数据 =====================

    df = pd.read_csv(CSV_PATH)

    required_cols = ["Name", "sequence"]

    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"CSV缺少必要列：{col}")

    df = df.dropna(subset=["Name", "sequence"]).copy()

    df["Name"] = df["Name"].astype(str).str.strip()
    df["sequence"] = (
        df["sequence"].astype(str).str.strip().str.upper()
    )

    if (df["Name"] == "").any():
        raise ValueError("Name列存在空值。")

    if (df["sequence"] == "").any():
        raise ValueError("sequence列存在空值。")

    # 原始代码以Name为字典Key，重复Name会覆盖之前的特征
    if df["Name"].duplicated().any():
        duplicated = df.loc[
            df["Name"].duplicated(keep=False), "Name"
        ].tolist()

        raise ValueError(
            f"Name存在重复，不能直接作为唯一字典Key。示例：{duplicated[:10]}"
        )

    print("样本数量:", len(df))
    print("序列长度统计:")
    print(df["sequence"].str.len().describe())

    print(
        "超过400 aa的序列数量:",
        int((df["sequence"].str.len() > MAX_LEN).sum())
    )

    # ===================== 加载ESM2 =====================

    esm_extractor = FeatureExtractorESM2(
        model_path=MODEL_PATH,
        device=device
    )

    esm_outputs = {}

    print("\n开始提取ESM2 Embedding...")

    # ===================== 批量提取 =====================

    for i in tqdm(
        range(0, len(df), BATCH_SIZE),
        total=(len(df) + BATCH_SIZE - 1) // BATCH_SIZE
    ):

        batch = df.iloc[i:i + BATCH_SIZE]

        names = batch["Name"].tolist()
        sequences = batch["sequence"].tolist()

        emb_batch, mask_batch = esm_extractor.extract(
            sequences
        )

        for j, name in enumerate(names):

            emb = emb_batch[j]
            mask = mask_batch[j]

            # 固定到400长度
            padded_emb, padded_mask = pad_to_max_len(
                emb,
                mask,
                MAX_LEN
            )

            esm_outputs[str(name)] = {
                "emb": padded_emb.contiguous(),
                "mask": padded_mask.contiguous()
            }

        # 释放当前Batch的临时变量
        del emb_batch, mask_batch

        if device == "cuda":
            torch.cuda.empty_cache()

    # ===================== 保存PKL =====================

    os.makedirs(
        os.path.dirname(SAVE_PATH),
        exist_ok=True
    )

    print("\n正在保存PKL...")

    with open(SAVE_PATH, "wb") as f:
        pickle.dump(
            esm_outputs,
            f,
            protocol=pickle.HIGHEST_PROTOCOL
        )

    # ===================== 检查输出 =====================

    print("\n========== PKL维度检查 ==========")

    for name, data in list(esm_outputs.items())[:10]:

        print(
            f"{name}: "
            f"emb={tuple(data['emb'].shape)}, "
            f"mask={tuple(data['mask'].shape)}, "
            f"dtype={data['emb'].dtype}"
        )

    print("================================")

    print("\n提取完成！")
    print("总样本数:", len(esm_outputs))
    print("保存位置:", SAVE_PATH)

    del esm_outputs
    gc.collect()

    if device == "cuda":
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
