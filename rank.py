#特征提取，利用ESM2的权重模型对新数据进行预测，但输出是Embedding（嵌入向量）作为特征
#将蛋白质的氨基酸序列（文本）转化为高维的数值向量（Embedding）
#通过 ESM-2 语言模型，将 2000 条蛋白质序列批量转化为统一长度（400）的高维特征矩阵，并保存为二进制文件，供后续机器学习模型训练使用。
#做的保留了 每个氨基酸的特征，并固定填充到了 400x1280(一个矩阵)。维度 ：[400,1280]     
#读取 CSV 后，真正送进 ESM-2 提取蛋白质特征的是 sequence 这一列。同时，Name 列也必须存在，因为它被用来给每条特征命名
import os
import torch
import pickle
import pandas as pd
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModel


class FeatureExtractorESM2(torch.nn.Module):
    def __init__(
        self,
        model_path="/data/caoying/softwares/esm2_t33_650M_UR50D",    #修改相应文件夹路径
        device="cuda"
    ):
        super().__init__()
        self.device = device

        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True) #分词器。如果设置 local_files_only=True：你必须手动从网上下载模型文件夹，重命名为 esm2_t33_650M_UR50D，并放在脚本所在的目录下。将 local_files_only 设置为 False。它会自动下载到默认缓存目录
        self.model = AutoModel.from_pretrained(model_path, local_files_only=True)

        self.model.to(device)
        self.model.eval()                  #冻结参数。仅用于推理（提取特征）
        for p in self.model.parameters():
            p.requires_grad = False

    @torch.no_grad()
    def extract(self, seqs):
        """
        不 padding，不 max_length
        返回 emb 和 mask（未 padding）
        """
        """
        不 padding，不 max_length
        返回 emb 和 mask（未 padding）
        """
        tokens = self.tokenizer(
            seqs,
            padding=False,
            truncation=False,
            return_tensors="pt")
        #将氨基酸字母（如 A, R, N...）转换为模型能理解的数字 ID
        # tokens = self.tokenizer(       
        #     seqs,
        #     #padding=False,  #batch=1
        #     #padding=True,#同一个批次序列填充到相同长度
        #     #truncation=False,
        #     padding=True,
        #     truncation=True,
        #     return_tensors="pt"
        #)

        tokens = {k: v.to(self.device) for k, v in tokens.items()}
        outputs = self.model(**tokens)   #把数字化的序列（你的数据）输入模型时，数据会经过模型内部的 33 层 Transformer

        emb = outputs.last_hidden_state  # (B, L, d)       数据流过所有层后，在最后一层输出。这个输出就是Embedding（嵌入向量）
        emb = emb[:, 1:-1, :]            # 标记去掉 BOS、EOS → (B, L-2, d)。蛋白质模型通常会在序列前后加上 BOS (开始) 和 EOS (结束)。 
        # 真实长度 mask
        mask = torch.ones(emb.shape[:2], dtype=torch.long)  # (B, L-2), 生成一个与序列等长的全 1 向量，表示这些位置都是真实的氨基酸。

        return emb.cpu(), mask.cpu()


def pad_to_max_len(emb, mask, max_len):
    """
    emb: (L, d)
    mask: (L)
    返回: padded_emb (max_len, d), padded_mask (max_len)
    """
    #该函数将不同长度的蛋白质 Embedding 统一处理为 max_len（截断/填充）。同步更新 Mask：对应的 Mask 也会补 0
    L, d = emb.shape
    if L >= max_len:
        return emb[:max_len], mask[:max_len]

    pad_len = max_len - L

    pad_emb = torch.zeros(pad_len, d)
    pad_mask = torch.zeros(pad_len, dtype=torch.long)

    padded_emb = torch.cat([emb, pad_emb], dim=0)       # (max_len, d)
    padded_mask = torch.cat([mask, pad_mask], dim=0)    # (max_len)

    return padded_emb, padded_mask


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # df = pd.read_csv("data/out/2000.csv")
    # df = pd.read_csv("/data/caoying/酶/enzyme_交接20260609/enzyme_train/data/酶筛/merged_KRD_S2_KRD_M_add.csv")
    df = pd.read_csv("/data/caoying/softwares/酶R2/enzyme_交接20260609/微调/测试/data/10k_PDM006.csv")
    
    esm_extractor = FeatureExtractorESM2(device=device)   #输出是tensor，形状是 (L, d)，其中 L 是序列长度，d 是嵌入维度（1280）

    esm_outputs = {}

    batch_size = 100
    max_len = 400   # 最终 embedding 长度

    print("\n🔹 Extracting ESM embeddings (afterwards padding to fixed length)...")

    for i in tqdm(range(0, len(df), batch_size)):
        batch = df.iloc[i:i + batch_size]
        names = batch["Name"].tolist()      # 使用 name 列作为字典 key，存储对应的 emb（特征向量）和 mask。
        sequences = batch["sequence"].tolist()

        emb_batch, mask_batch = esm_extractor.extract(sequences)

        for j, name in enumerate(names):
            emb = emb_batch[j]   # (L, d)
            mask = mask_batch[j] # (L)
            #print("emb_shape:", emb.shape)
            #print("mask_shape:", mask.shape)
            #print(mask)


            padded_emb, padded_mask = pad_to_max_len(emb, mask, max_len)
            #print("padded_emb_shape:", padded_emb.shape)
            #print("padded_mask_shape:", padded_mask.shape)
            #print(padded_mask)
    
            esm_outputs[str(name)] = {           # key 用 name，value是高维特征（Embedding）和掩码（Mask ）。 嵌套字典
                "emb": padded_emb,
                "mask": padded_mask
            }

    #save_path = "esm_feats_emb_mask.pkl"
    save_path = "/data/caoying/softwares/酶R2/enzyme_交接20260609/微调/测试/data/10k_PDM006.pkl"
    # save_path = "ESM_KRD_M_45%.pkl"
    with open(save_path, "wb") as f:
        pickle.dump(esm_outputs, f)

    print("\n========== Pkl维度检查 ==========")
    for name, data in list(esm_outputs.items())[:10]:
        print(
            f"{name}: "
            f"emb={tuple(data['emb'].shape)}, "
            f"mask={tuple(data['mask'].shape)}"
        )
    print("================================")

    print(f"\n  ✅ Saved: {len(esm_outputs)} entries → {save_path}")


if __name__ == "__main__":
    main()


(enzymes) caoying@len-06:~/softwares/酶R2/enzyme_交接20260609/微调/测试$ python /data/caoying/softwares/酶R2/enzyme_交接20260609/enzyme_train/feature/exc_esm.py
Some weights of EsmModel were not initialized from the model checkpoint at /data/caoying/softwares/esm2_t33_650M_UR50D and are newly initialized: ['esm.pooler.dense.bias', 'esm.pooler.dense.weight']
You should probably TRAIN this model on a down-stream task to be able to use it for predictions and inference.

🔹 Extracting ESM embeddings (afterwards padding to fixed length)...
  0%|                                                                                                                                              | 0/96 [00:00<?, ?it/s]
Traceback (most recent call last):
  File "/data/caoying/miniconda3/envs/enzymes/lib/python3.11/site-packages/transformers/tokenization_utils_base.py", line 748, in convert_to_tensors
    tensor = as_tensor(value)
             ^^^^^^^^^^^^^^^^
  File "/data/caoying/miniconda3/envs/enzymes/lib/python3.11/site-packages/transformers/tokenization_utils_base.py", line 720, in as_tensor
    return torch.tensor(value)
           ^^^^^^^^^^^^^^^^^^^
ValueError: expected sequence of length 528 at dim 1 (got 355)

The above exception was the direct cause of the following exception:

Traceback (most recent call last):
  File "/data/caoying/softwares/酶R2/enzyme_交接20260609/enzyme_train/feature/exc_esm.py", line 149, in <module>
    main()
  File "/data/caoying/softwares/酶R2/enzyme_交接20260609/enzyme_train/feature/exc_esm.py", line 110, in main
    emb_batch, mask_batch = esm_extractor.extract(sequences)
                            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/data/caoying/miniconda3/envs/enzymes/lib/python3.11/site-packages/torch/utils/_contextlib.py", line 115, in decorate_context
    return func(*args, **kwargs)
           ^^^^^^^^^^^^^^^^^^^^^
  File "/data/caoying/softwares/酶R2/enzyme_交接20260609/enzyme_train/feature/exc_esm.py", line 41, in extract
    tokens = self.tokenizer(
             ^^^^^^^^^^^^^^^
  File "/data/caoying/miniconda3/envs/enzymes/lib/python3.11/site-packages/transformers/tokenization_utils_base.py", line 2798, in __call__
    encodings = self._call_one(text=text, text_pair=text_pair, **all_kwargs)
                ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/data/caoying/miniconda3/envs/enzymes/lib/python3.11/site-packages/transformers/tokenization_utils_base.py", line 2884, in _call_one
    return self.batch_encode_plus(
           ^^^^^^^^^^^^^^^^^^^^^^^
  File "/data/caoying/miniconda3/envs/enzymes/lib/python3.11/site-packages/transformers/tokenization_utils_base.py", line 3075, in batch_encode_plus
    return self._batch_encode_plus(
           ^^^^^^^^^^^^^^^^^^^^^^^^
  File "/data/caoying/miniconda3/envs/enzymes/lib/python3.11/site-packages/transformers/tokenization_utils.py", line 807, in _batch_encode_plus
    batch_outputs = self._batch_prepare_for_model(
                    ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/data/caoying/miniconda3/envs/enzymes/lib/python3.11/site-packages/transformers/tokenization_utils.py", line 887, in _batch_prepare_for_model
    batch_outputs = BatchEncoding(batch_outputs, tensor_type=return_tensors)
                    ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/data/caoying/miniconda3/envs/enzymes/lib/python3.11/site-packages/transformers/tokenization_utils_base.py", line 223, in __init__
    self.convert_to_tensors(tensor_type=tensor_type, prepend_batch_axis=prepend_batch_axis)
  File "/data/caoying/miniconda3/envs/enzymes/lib/python3.11/site-packages/transformers/tokenization_utils_base.py", line 764, in convert_to_tensors
    raise ValueError(
ValueError: Unable to create tensor, you should probably activate truncation and/or padding with 'padding=True' 'truncation=True' to have batched tensors with the same length. Perhaps your features (`input_ids` in this case) have excessive nesting (inputs type `list` where type `int` is expected).
