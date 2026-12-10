nohup: 忽略输入
读取CSV...
浓度特征处理完成：
Train: (24832, 2)
Val: (3267, 2)
Test: (3271, 2)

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

模型参数量： 339411
训练集类别数量： [20052, 2750, 2030]
类别权重： [0.43839106 1.1837888  1.3778201 ]

========== 开始训练 ==========
Epoch 001/200 | Train Loss 0.8474 | Val Loss 0.7639 | Train Acc 0.7916 | Val Acc 0.7441 | Val BAcc 0.5123 | Val Macro-F1 0.4215 | LR 1.00e-04
  --> 保存最佳模型：/data/caoying/softwares/酶R2/enzyme_交接20260609/微调/KRD/31k/model_ECFP4_三分类_双浓度/best_model.pth
Epoch 002/200 | Train Loss 0.6927 | Val Loss 0.7445 | Train Acc 0.8021 | Val Acc 0.7303 | Val BAcc 0.5428 | Val Macro-F1 0.4322 | LR 1.00e-04
  --> 保存最佳模型：/data/caoying/softwares/酶R2/enzyme_交接20260609/微调/KRD/31k/model_ECFP4_三分类_双浓度/best_model.pth
Epoch 003/200 | Train Loss 0.6407 | Val Loss 0.7319 | Train Acc 0.8089 | Val Acc 0.7536 | Val BAcc 0.5386 | Val Macro-F1 0.4812 | LR 1.00e-04
  --> 保存最佳模型：/data/caoying/softwares/酶R2/enzyme_交接20260609/微调/KRD/31k/model_ECFP4_三分类_双浓度/best_model.pth
Epoch 004/200 | Train Loss 0.6029 | Val Loss 0.7514 | Train Acc 0.8215 | Val Acc 0.7414 | Val BAcc 0.5804 | Val Macro-F1 0.4972 | LR 1.00e-04
  --> 保存最佳模型：/data/caoying/softwares/酶R2/enzyme_交接20260609/微调/KRD/31k/model_ECFP4_三分类_双浓度/best_model.pth
Epoch 005/200 | Train Loss 0.5808 | Val Loss 0.7390 | Train Acc 0.8259 | Val Acc 0.7444 | Val BAcc 0.5318 | Val Macro-F1 0.5117 | LR 1.00e-04
  --> 保存最佳模型：/data/caoying/softwares/酶R2/enzyme_交接20260609/微调/KRD/31k/model_ECFP4_三分类_双浓度/best_model.pth
Epoch 006/200 | Train Loss 0.5614 | Val Loss 0.7177 | Train Acc 0.8312 | Val Acc 0.7444 | Val BAcc 0.6138 | Val Macro-F1 0.5286 | LR 1.00e-04
  --> 保存最佳模型：/data/caoying/softwares/酶R2/enzyme_交接20260609/微调/KRD/31k/model_ECFP4_三分类_双浓度/best_model.pth
Epoch 007/200 | Train Loss 0.5432 | Val Loss 0.7100 | Train Acc 0.8363 | Val Acc 0.7643 | Val BAcc 0.5861 | Val Macro-F1 0.5434 | LR 1.00e-04
  --> 保存最佳模型：/data/caoying/softwares/酶R2/enzyme_交接20260609/微调/KRD/31k/model_ECFP4_三分类_双浓度/best_model.pth
Epoch 008/200 | Train Loss 0.5316 | Val Loss 0.7408 | Train Acc 0.8399 | Val Acc 0.7257 | Val BAcc 0.5906 | Val Macro-F1 0.5263 | LR 1.00e-04
Epoch 009/200 | Train Loss 0.5205 | Val Loss 0.7654 | Train Acc 0.8440 | Val Acc 0.7254 | Val BAcc 0.5993 | Val Macro-F1 0.5214 | LR 1.00e-04
Epoch 010/200 | Train Loss 0.5070 | Val Loss 0.6993 | Train Acc 0.8460 | Val Acc 0.7515 | Val BAcc 0.5765 | Val Macro-F1 0.5418 | LR 1.00e-04
Epoch 011/200 | Train Loss 0.5018 | Val Loss 0.6623 | Train Acc 0.8476 | Val Acc 0.7769 | Val BAcc 0.6062 | Val Macro-F1 0.5660 | LR 1.00e-04
  --> 保存最佳模型：/data/caoying/softwares/酶R2/enzyme_交接20260609/微调/KRD/31k/model_ECFP4_三分类_双浓度/best_model.pth
Epoch 012/200 | Train Loss 0.4970 | Val Loss 0.7595 | Train Acc 0.8492 | Val Acc 0.7600 | Val BAcc 0.5463 | Val Macro-F1 0.5236 | LR 1.00e-04
Epoch 013/200 | Train Loss 0.4852 | Val Loss 0.7359 | Train Acc 0.8527 | Val Acc 0.7429 | Val BAcc 0.5767 | Val Macro-F1 0.5356 | LR 1.00e-04
Epoch 014/200 | Train Loss 0.4755 | Val Loss 0.7347 | Train Acc 0.8528 | Val Acc 0.7417 | Val BAcc 0.5994 | Val Macro-F1 0.5440 | LR 1.00e-04
Epoch 015/200 | Train Loss 0.4710 | Val Loss 0.7354 | Train Acc 0.8540 | Val Acc 0.7337 | Val BAcc 0.5725 | Val Macro-F1 0.5309 | LR 1.00e-04
Epoch 016/200 | Train Loss 0.4672 | Val Loss 0.7505 | Train Acc 0.8582 | Val Acc 0.7557 | Val BAcc 0.5745 | Val Macro-F1 0.5311 | LR 1.00e-04
Epoch 017/200 | Train Loss 0.4570 | Val Loss 0.7586 | Train Acc 0.8592 | Val Acc 0.7567 | Val BAcc 0.5917 | Val Macro-F1 0.5364 | LR 1.00e-04
Epoch 018/200 | Train Loss 0.4496 | Val Loss 0.7746 | Train Acc 0.8600 | Val Acc 0.7677 | Val BAcc 0.5832 | Val Macro-F1 0.5394 | LR 5.00e-05
Epoch 019/200 | Train Loss 0.4206 | Val Loss 0.7370 | Train Acc 0.8717 | Val Acc 0.7567 | Val BAcc 0.6065 | Val Macro-F1 0.5475 | LR 5.00e-05
Epoch 020/200 | Train Loss 0.4143 | Val Loss 0.7536 | Train Acc 0.8724 | Val Acc 0.7487 | Val BAcc 0.5863 | Val Macro-F1 0.5433 | LR 5.00e-05
Epoch 021/200 | Train Loss 0.4083 | Val Loss 0.7835 | Train Acc 0.8747 | Val Acc 0.7631 | Val BAcc 0.5856 | Val Macro-F1 0.5438 | LR 5.00e-05
Epoch 022/200 | Train Loss 0.4049 | Val Loss 0.7315 | Train Acc 0.8759 | Val Acc 0.7466 | Val BAcc 0.6184 | Val Macro-F1 0.5532 | LR 5.00e-05
Epoch 023/200 | Train Loss 0.3955 | Val Loss 0.7881 | Train Acc 0.8762 | Val Acc 0.7334 | Val BAcc 0.5863 | Val Macro-F1 0.5288 | LR 5.00e-05
Epoch 024/200 | Train Loss 0.3921 | Val Loss 0.7745 | Train Acc 0.8780 | Val Acc 0.7291 | Val BAcc 0.6203 | Val Macro-F1 0.5371 | LR 5.00e-05
Epoch 025/200 | Train Loss 0.3899 | Val Loss 0.7796 | Train Acc 0.8804 | Val Acc 0.7309 | Val BAcc 0.6075 | Val Macro-F1 0.5356 | LR 2.50e-05
Epoch 026/200 | Train Loss 0.3708 | Val Loss 0.8062 | Train Acc 0.8849 | Val Acc 0.7499 | Val BAcc 0.5907 | Val Macro-F1 0.5424 | LR 2.50e-05
Epoch 027/200 | Train Loss 0.3662 | Val Loss 0.8261 | Train Acc 0.8859 | Val Acc 0.7490 | Val BAcc 0.5801 | Val Macro-F1 0.5304 | LR 2.50e-05
Epoch 028/200 | Train Loss 0.3619 | Val Loss 0.7933 | Train Acc 0.8891 | Val Acc 0.7585 | Val BAcc 0.5955 | Val Macro-F1 0.5489 | LR 2.50e-05
Epoch 029/200 | Train Loss 0.3610 | Val Loss 0.8325 | Train Acc 0.8902 | Val Acc 0.7496 | Val BAcc 0.5745 | Val Macro-F1 0.5352 | LR 2.50e-05
Epoch 030/200 | Train Loss 0.3552 | Val Loss 0.8521 | Train Acc 0.8903 | Val Acc 0.7481 | Val BAcc 0.5843 | Val Macro-F1 0.5323 | LR 2.50e-05
Epoch 031/200 | Train Loss 0.3534 | Val Loss 0.8423 | Train Acc 0.8910 | Val Acc 0.7597 | Val BAcc 0.5680 | Val Macro-F1 0.5415 | LR 2.50e-05
Epoch 032/200 | Train Loss 0.3520 | Val Loss 0.8706 | Train Acc 0.8892 | Val Acc 0.7407 | Val BAcc 0.5908 | Val Macro-F1 0.5339 | LR 1.25e-05
Epoch 033/200 | Train Loss 0.3384 | Val Loss 0.8409 | Train Acc 0.8969 | Val Acc 0.7493 | Val BAcc 0.5835 | Val Macro-F1 0.5363 | LR 1.25e-05
Epoch 034/200 | Train Loss 0.3384 | Val Loss 0.8158 | Train Acc 0.8968 | Val Acc 0.7490 | Val BAcc 0.5992 | Val Macro-F1 0.5426 | LR 1.25e-05
Epoch 035/200 | Train Loss 0.3338 | Val Loss 0.8227 | Train Acc 0.8977 | Val Acc 0.7469 | Val BAcc 0.6016 | Val Macro-F1 0.5434 | LR 1.25e-05
Epoch 036/200 | Train Loss 0.3332 | Val Loss 0.8473 | Train Acc 0.8962 | Val Acc 0.7530 | Val BAcc 0.5828 | Val Macro-F1 0.5386 | LR 1.25e-05

早停：连续25轮验证集没有改善。

最佳Epoch：11
最佳Val Macro-F1：0.5660
已加载最佳模型 Epoch=11

========== Train最终评价 ==========
loss: 0.455487
accuracy: 0.863966
balanced_accuracy: 0.733515
macro_f1: 0.705926
weighted_f1: 0.867740
macro_precision: 0.684317
macro_recall: 0.733515

分类报告：
              precision    recall  f1-score   support

         无活性     0.9531    0.9225    0.9375     20052
         低活性     0.4774    0.5022    0.4895      2750
        中高活性     0.6225    0.7759    0.6908      2030

    accuracy                         0.8640     24832
   macro avg     0.6843    0.7335    0.7059     24832
weighted avg     0.8734    0.8640    0.8677     24832

MCC: 0.6104615100625604
Cohen Kappa: 0.6086608338338528

========== Val最终评价 ==========
loss: 0.662270
accuracy: 0.776860
balanced_accuracy: 0.606218
macro_f1: 0.565967
weighted_f1: 0.792675
macro_precision: 0.541931
macro_recall: 0.606218

分类报告：
              precision    recall  f1-score   support

         无活性     0.9297    0.8518    0.8891      2639
         低活性     0.2260    0.2894    0.2538       349
        中高活性     0.4701    0.6774    0.5551       279

    accuracy                         0.7769      3267
   macro avg     0.5419    0.6062    0.5660      3267
weighted avg     0.8153    0.7769    0.7927      3267

MCC: 0.4149009797175679
Cohen Kappa: 0.4081442316724593

========== Test最终评价 ==========
loss: 0.635682
accuracy: 0.814736
balanced_accuracy: 0.584238
macro_f1: 0.580150
weighted_f1: 0.815721
macro_precision: 0.576324
macro_recall: 0.584238

分类报告：
              precision    recall  f1-score   support

         无活性     0.9178    0.9123    0.9150      2644
         低活性     0.2989    0.2997    0.2993       357
        中高活性     0.5123    0.5407    0.5261       270

    accuracy                         0.8147      3271
   macro avg     0.5763    0.5842    0.5801      3271
weighted avg     0.8168    0.8147    0.8157      3271

MCC: 0.4410913426074371
Cohen Kappa: 0.4410364968320083

========== 训练完成 ==========
最佳模型： /data/caoying/softwares/酶R2/enzyme_交接20260609/微调/KRD/31k/model_ECFP4_三分类_双浓度/best_model.pth
结果保存目录： /data/caoying/softwares/酶R2/enzyme_交接20260609/微调/KRD/31k/model_ECFP4_三分类_双浓度
