nohup: 忽略输入
读取CSV...

========== 原始划分统计 ==========
Train: 24832
Val:   3267
Test:  3271

Train类别分布：
Class 0 (无活性):  20052 ( 80.75%)
Class 1 (低活性):   2750 ( 11.07%)
Class 2 (中高活性):   2030 (  8.17%)

Val类别分布：
Class 0 (无活性):   2639 ( 80.78%)
Class 1 (低活性):    349 ( 10.68%)
Class 2 (中高活性):    279 (  8.54%)

Test类别分布：
Class 0 (无活性):   2644 ( 80.83%)
Class 1 (低活性):    357 ( 10.91%)
Class 2 (中高活性):    270 (  8.25%)

加载ESM2 memmap...
ESM2特征匹配酶数量：328
ESM2特征维度：1280
MolFormer特征条目数：96
MolFormer规范化SMILES条目数：96
MolFormer匹配底物数量：96
MolFormer特征维度：768

模型参数量： 1611523
训练集类别数量： [20052, 2750, 2030]
类别权重： [0.43839106 1.1837888  1.3778201 ]

========== 开始训练 ==========
Epoch 001/200 | Train Loss 0.8199 | Val Loss 0.7812 | Train Acc 0.7917 | Val Acc 0.7055 | Val BAcc 0.5132 | Val Macro-F1 0.4667 | LR 1.00e-04
  --> 保存最佳模型：/data/caoying/softwares/酶R2/enzyme_交接20260609/微调/KRD/31k/model_ECFP4_三分类_无浓度/best_model.pth
Epoch 002/200 | Train Loss 0.6799 | Val Loss 0.7485 | Train Acc 0.7960 | Val Acc 0.7619 | Val BAcc 0.5287 | Val Macro-F1 0.4837 | LR 1.00e-04
  --> 保存最佳模型：/data/caoying/softwares/酶R2/enzyme_交接20260609/微调/KRD/31k/model_ECFP4_三分类_无浓度/best_model.pth
Epoch 003/200 | Train Loss 0.6331 | Val Loss 0.7404 | Train Acc 0.8035 | Val Acc 0.7686 | Val BAcc 0.5131 | Val Macro-F1 0.4992 | LR 1.00e-04
  --> 保存最佳模型：/data/caoying/softwares/酶R2/enzyme_交接20260609/微调/KRD/31k/model_ECFP4_三分类_无浓度/best_model.pth
Epoch 004/200 | Train Loss 0.6012 | Val Loss 0.7689 | Train Acc 0.8130 | Val Acc 0.7123 | Val BAcc 0.5729 | Val Macro-F1 0.4804 | LR 1.00e-04
Epoch 005/200 | Train Loss 0.5833 | Val Loss 0.7032 | Train Acc 0.8185 | Val Acc 0.7542 | Val BAcc 0.5983 | Val Macro-F1 0.5309 | LR 1.00e-04
  --> 保存最佳模型：/data/caoying/softwares/酶R2/enzyme_交接20260609/微调/KRD/31k/model_ECFP4_三分类_无浓度/best_model.pth
Epoch 006/200 | Train Loss 0.5680 | Val Loss 0.7004 | Train Acc 0.8224 | Val Acc 0.7239 | Val BAcc 0.5697 | Val Macro-F1 0.5306 | LR 1.00e-04
Epoch 007/200 | Train Loss 0.5532 | Val Loss 0.7716 | Train Acc 0.8273 | Val Acc 0.7132 | Val BAcc 0.5960 | Val Macro-F1 0.5090 | LR 1.00e-04
Epoch 008/200 | Train Loss 0.5391 | Val Loss 0.7833 | Train Acc 0.8332 | Val Acc 0.7355 | Val BAcc 0.5928 | Val Macro-F1 0.5182 | LR 1.00e-04
Epoch 009/200 | Train Loss 0.5294 | Val Loss 0.7442 | Train Acc 0.8334 | Val Acc 0.7319 | Val BAcc 0.6129 | Val Macro-F1 0.5200 | LR 1.00e-04
Epoch 010/200 | Train Loss 0.5155 | Val Loss 0.8040 | Train Acc 0.8403 | Val Acc 0.7215 | Val BAcc 0.6001 | Val Macro-F1 0.5005 | LR 1.00e-04
Epoch 011/200 | Train Loss 0.5146 | Val Loss 0.7669 | Train Acc 0.8395 | Val Acc 0.7383 | Val BAcc 0.5610 | Val Macro-F1 0.5209 | LR 1.00e-04
Epoch 012/200 | Train Loss 0.5004 | Val Loss 0.7512 | Train Acc 0.8447 | Val Acc 0.7352 | Val BAcc 0.5915 | Val Macro-F1 0.5224 | LR 1.00e-04
Epoch 013/200 | Train Loss 0.4930 | Val Loss 0.7160 | Train Acc 0.8467 | Val Acc 0.7404 | Val BAcc 0.6313 | Val Macro-F1 0.5537 | LR 5.00e-05
  --> 保存最佳模型：/data/caoying/softwares/酶R2/enzyme_交接20260609/微调/KRD/31k/model_ECFP4_三分类_无浓度/best_model.pth
Epoch 014/200 | Train Loss 0.4683 | Val Loss 0.7199 | Train Acc 0.8537 | Val Acc 0.7557 | Val BAcc 0.6303 | Val Macro-F1 0.5423 | LR 5.00e-05
Epoch 015/200 | Train Loss 0.4555 | Val Loss 0.8070 | Train Acc 0.8572 | Val Acc 0.7215 | Val BAcc 0.6065 | Val Macro-F1 0.5214 | LR 5.00e-05
Epoch 016/200 | Train Loss 0.4534 | Val Loss 0.7334 | Train Acc 0.8606 | Val Acc 0.7472 | Val BAcc 0.6228 | Val Macro-F1 0.5460 | LR 5.00e-05
Epoch 017/200 | Train Loss 0.4471 | Val Loss 0.7626 | Train Acc 0.8609 | Val Acc 0.7374 | Val BAcc 0.6228 | Val Macro-F1 0.5425 | LR 5.00e-05
Epoch 018/200 | Train Loss 0.4400 | Val Loss 0.8006 | Train Acc 0.8626 | Val Acc 0.7306 | Val BAcc 0.6083 | Val Macro-F1 0.5321 | LR 5.00e-05
Epoch 019/200 | Train Loss 0.4360 | Val Loss 0.7877 | Train Acc 0.8653 | Val Acc 0.7417 | Val BAcc 0.6237 | Val Macro-F1 0.5437 | LR 5.00e-05
Epoch 020/200 | Train Loss 0.4312 | Val Loss 0.8005 | Train Acc 0.8656 | Val Acc 0.7417 | Val BAcc 0.6121 | Val Macro-F1 0.5376 | LR 2.50e-05
Epoch 021/200 | Train Loss 0.4116 | Val Loss 0.8072 | Train Acc 0.8689 | Val Acc 0.7361 | Val BAcc 0.6288 | Val Macro-F1 0.5466 | LR 2.50e-05
Epoch 022/200 | Train Loss 0.4024 | Val Loss 0.7670 | Train Acc 0.8731 | Val Acc 0.7518 | Val BAcc 0.6295 | Val Macro-F1 0.5551 | LR 2.50e-05
  --> 保存最佳模型：/data/caoying/softwares/酶R2/enzyme_交接20260609/微调/KRD/31k/model_ECFP4_三分类_无浓度/best_model.pth
Epoch 023/200 | Train Loss 0.4013 | Val Loss 0.8044 | Train Acc 0.8735 | Val Acc 0.7386 | Val BAcc 0.6291 | Val Macro-F1 0.5448 | LR 2.50e-05
Epoch 024/200 | Train Loss 0.3986 | Val Loss 0.8259 | Train Acc 0.8728 | Val Acc 0.7377 | Val BAcc 0.5903 | Val Macro-F1 0.5273 | LR 2.50e-05
Epoch 025/200 | Train Loss 0.3983 | Val Loss 0.8376 | Train Acc 0.8733 | Val Acc 0.7254 | Val BAcc 0.5965 | Val Macro-F1 0.5224 | LR 2.50e-05
Epoch 026/200 | Train Loss 0.3927 | Val Loss 0.8115 | Train Acc 0.8738 | Val Acc 0.7377 | Val BAcc 0.6115 | Val Macro-F1 0.5316 | LR 2.50e-05
Epoch 027/200 | Train Loss 0.3910 | Val Loss 0.8156 | Train Acc 0.8775 | Val Acc 0.7392 | Val BAcc 0.6309 | Val Macro-F1 0.5449 | LR 1.25e-05
Epoch 028/200 | Train Loss 0.3799 | Val Loss 0.8301 | Train Acc 0.8804 | Val Acc 0.7392 | Val BAcc 0.6075 | Val Macro-F1 0.5349 | LR 1.25e-05
Epoch 029/200 | Train Loss 0.3788 | Val Loss 0.8261 | Train Acc 0.8781 | Val Acc 0.7493 | Val BAcc 0.6283 | Val Macro-F1 0.5512 | LR 1.25e-05
Epoch 030/200 | Train Loss 0.3726 | Val Loss 0.8365 | Train Acc 0.8812 | Val Acc 0.7435 | Val BAcc 0.6223 | Val Macro-F1 0.5437 | LR 1.25e-05
Epoch 031/200 | Train Loss 0.3718 | Val Loss 0.8525 | Train Acc 0.8816 | Val Acc 0.7414 | Val BAcc 0.6193 | Val Macro-F1 0.5404 | LR 1.25e-05
Epoch 032/200 | Train Loss 0.3721 | Val Loss 0.8315 | Train Acc 0.8799 | Val Acc 0.7355 | Val BAcc 0.6315 | Val Macro-F1 0.5442 | LR 1.25e-05
Epoch 033/200 | Train Loss 0.3682 | Val Loss 0.8339 | Train Acc 0.8847 | Val Acc 0.7420 | Val BAcc 0.6340 | Val Macro-F1 0.5505 | LR 1.25e-05
Epoch 034/200 | Train Loss 0.3661 | Val Loss 0.8267 | Train Acc 0.8834 | Val Acc 0.7438 | Val BAcc 0.6319 | Val Macro-F1 0.5494 | LR 6.25e-06
Epoch 035/200 | Train Loss 0.3620 | Val Loss 0.8346 | Train Acc 0.8863 | Val Acc 0.7395 | Val BAcc 0.6260 | Val Macro-F1 0.5453 | LR 6.25e-06
Epoch 036/200 | Train Loss 0.3576 | Val Loss 0.8396 | Train Acc 0.8861 | Val Acc 0.7392 | Val BAcc 0.6220 | Val Macro-F1 0.5416 | LR 6.25e-06
Epoch 037/200 | Train Loss 0.3575 | Val Loss 0.8474 | Train Acc 0.8847 | Val Acc 0.7358 | Val BAcc 0.6200 | Val Macro-F1 0.5405 | LR 6.25e-06
Epoch 038/200 | Train Loss 0.3562 | Val Loss 0.8533 | Train Acc 0.8853 | Val Acc 0.7392 | Val BAcc 0.6170 | Val Macro-F1 0.5417 | LR 6.25e-06
Epoch 039/200 | Train Loss 0.3574 | Val Loss 0.8576 | Train Acc 0.8854 | Val Acc 0.7383 | Val BAcc 0.6126 | Val Macro-F1 0.5395 | LR 6.25e-06
Epoch 040/200 | Train Loss 0.3557 | Val Loss 0.8478 | Train Acc 0.8869 | Val Acc 0.7401 | Val BAcc 0.6156 | Val Macro-F1 0.5418 | LR 6.25e-06
Epoch 041/200 | Train Loss 0.3520 | Val Loss 0.8411 | Train Acc 0.8874 | Val Acc 0.7349 | Val BAcc 0.6261 | Val Macro-F1 0.5433 | LR 3.13e-06
Epoch 042/200 | Train Loss 0.3491 | Val Loss 0.8549 | Train Acc 0.8880 | Val Acc 0.7377 | Val BAcc 0.6188 | Val Macro-F1 0.5416 | LR 3.13e-06
Epoch 043/200 | Train Loss 0.3521 | Val Loss 0.8515 | Train Acc 0.8878 | Val Acc 0.7410 | Val BAcc 0.6234 | Val Macro-F1 0.5459 | LR 3.13e-06
Epoch 044/200 | Train Loss 0.3496 | Val Loss 0.8529 | Train Acc 0.8878 | Val Acc 0.7392 | Val BAcc 0.6259 | Val Macro-F1 0.5451 | LR 3.13e-06
Epoch 045/200 | Train Loss 0.3481 | Val Loss 0.8554 | Train Acc 0.8895 | Val Acc 0.7386 | Val BAcc 0.6254 | Val Macro-F1 0.5448 | LR 3.13e-06
Epoch 046/200 | Train Loss 0.3489 | Val Loss 0.8619 | Train Acc 0.8882 | Val Acc 0.7368 | Val BAcc 0.6166 | Val Macro-F1 0.5399 | LR 3.13e-06
Epoch 047/200 | Train Loss 0.3496 | Val Loss 0.8532 | Train Acc 0.8892 | Val Acc 0.7435 | Val BAcc 0.6225 | Val Macro-F1 0.5457 | LR 3.13e-06

早停：连续25轮验证集没有改善。

最佳Epoch：22
最佳Val Macro-F1：0.5551
已加载最佳模型 Epoch=22

========== Train最终评价 ==========
loss: 0.355052
accuracy: 0.889457
balanced_accuracy: 0.809038
macro_f1: 0.770468
weighted_f1: 0.894232
macro_precision: 0.740124
macro_recall: 0.809038

分类报告：
              precision    recall  f1-score   support

         无活性     0.9702    0.9262    0.9477     20052
         低活性     0.5630    0.6502    0.6034      2750
        中高活性     0.6872    0.8507    0.7603      2030

    accuracy                         0.8895     24832
   macro avg     0.7401    0.8090    0.7705     24832
weighted avg     0.9019    0.8895    0.8942     24832

MCC: 0.6923549494231162
Cohen Kappa: 0.6886605914627706

========== Val最终评价 ==========
loss: 0.767030
accuracy: 0.751760
balanced_accuracy: 0.629532
macro_f1: 0.555100
weighted_f1: 0.776770
macro_precision: 0.526803
macro_recall: 0.629532

分类报告：
              precision    recall  f1-score   support

         无活性     0.9425    0.8071    0.8696      2639
         低活性     0.2625    0.3467    0.2988       349
        中高活性     0.3755    0.7348    0.4970       279

    accuracy                         0.7518      3267
   macro avg     0.5268    0.6295    0.5551      3267
weighted avg     0.8214    0.7518    0.7768      3267

MCC: 0.4146353415073194
Cohen Kappa: 0.397274430916262

========== Test最终评价 ==========
loss: 0.697705
accuracy: 0.807398
balanced_accuracy: 0.586169
macro_f1: 0.577205
weighted_f1: 0.812768
macro_precision: 0.569498
macro_recall: 0.586169

分类报告：
              precision    recall  f1-score   support

         无活性     0.9228    0.9002    0.9114      2644
         低活性     0.2978    0.3361    0.3158       357
        中高活性     0.4879    0.5222    0.5045       270

    accuracy                         0.8074      3271
   macro avg     0.5695    0.5862    0.5772      3271
weighted avg     0.8187    0.8074    0.8128      3271

MCC: 0.43750753110454943
Cohen Kappa: 0.436753416001032

========== 训练完成 ==========
最佳模型： /data/caoying/softwares/酶R2/enzyme_交接20260609/微调/KRD/31k/model_ECFP4_三分类_无浓度/best_model.pth
结果保存目录： /data/caoying/softwares/酶R2/enzyme_交接20260609/微调/KRD/31k/model_ECFP4_三分类_无浓度
