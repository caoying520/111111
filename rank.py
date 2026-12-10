nohup: 忽略输入
读取数据...

全部数据类别分布：
Class
0    25335
1     3456
2     2579
Name: count, dtype: int64

========== 数据划分 ==========
Train: 24832
Val: 3267
Test: 3271
未进入三个划分文件的CSV样本: 0

Train类别分布:
Class 0 无活性: 20052 (80.75%)
Class 1 低活性: 2750 (11.07%)
Class 2 中高活性: 2030 (8.17%)

Val类别分布:
Class 0 无活性: 2639 (80.78%)
Class 1 低活性: 349 (10.68%)
Class 2 中高活性: 279 (8.54%)

Test类别分布:
Class 0 无活性: 2644 (80.83%)
Class 1 低活性: 357 (10.91%)
Class 2 中高活性: 270 (8.25%)

酶浓度统计（统一为nM）:
Train: 50.0 1000.0 1000.0
Val: 50.0 1000.0 1000.0
Test: 50.0 1000.0 1000.0

加载ESM2特征...
ESM2匹配酶数量: 328

加载MolFormer特征...
MolFormer特征条目数: 96
规范化SMILES条目数: 96
MolFormer匹配底物数量: 96

模型参数量: 338339
训练集类别数量: [20052, 2750, 2030]
类别权重: [0.43839106 1.1837888  1.3778201 ]

========== 开始训练 ==========
Epoch 001 | Train Loss=0.8852 | Val Loss=0.8101 | Train Acc=0.7926 | Val Acc=0.7548 | Val BAcc=0.4837 | Val Macro-F1=0.4464 | LR=1.00e-04
  --> 保存最佳模型
Epoch 002 | Train Loss=0.7443 | Val Loss=0.7528 | Train Acc=0.7944 | Val Acc=0.7502 | Val BAcc=0.5309 | Val Macro-F1=0.4720 | LR=1.00e-04
  --> 保存最佳模型
Epoch 003 | Train Loss=0.6846 | Val Loss=0.7344 | Train Acc=0.7994 | Val Acc=0.7279 | Val BAcc=0.5763 | Val Macro-F1=0.4882 | LR=1.00e-04
  --> 保存最佳模型
Epoch 004 | Train Loss=0.6619 | Val Loss=0.7595 | Train Acc=0.8040 | Val Acc=0.7126 | Val BAcc=0.5707 | Val Macro-F1=0.4861 | LR=1.00e-04
Epoch 005 | Train Loss=0.6402 | Val Loss=0.7647 | Train Acc=0.8069 | Val Acc=0.7215 | Val BAcc=0.5607 | Val Macro-F1=0.4640 | LR=1.00e-04
Epoch 006 | Train Loss=0.6251 | Val Loss=0.7236 | Train Acc=0.8096 | Val Acc=0.7539 | Val BAcc=0.5808 | Val Macro-F1=0.5118 | LR=1.00e-04
  --> 保存最佳模型
Epoch 007 | Train Loss=0.6096 | Val Loss=0.7505 | Train Acc=0.8138 | Val Acc=0.7358 | Val BAcc=0.5956 | Val Macro-F1=0.4928 | LR=1.00e-04
Epoch 008 | Train Loss=0.5955 | Val Loss=0.7055 | Train Acc=0.8172 | Val Acc=0.7499 | Val BAcc=0.6049 | Val Macro-F1=0.5272 | LR=1.00e-04
  --> 保存最佳模型
Epoch 009 | Train Loss=0.5900 | Val Loss=0.7890 | Train Acc=0.8204 | Val Acc=0.7110 | Val BAcc=0.5828 | Val Macro-F1=0.5025 | LR=1.00e-04
Epoch 010 | Train Loss=0.5780 | Val Loss=0.7721 | Train Acc=0.8234 | Val Acc=0.7395 | Val BAcc=0.5755 | Val Macro-F1=0.4994 | LR=1.00e-04
Epoch 011 | Train Loss=0.5784 | Val Loss=0.7453 | Train Acc=0.8250 | Val Acc=0.7212 | Val BAcc=0.5958 | Val Macro-F1=0.5194 | LR=1.00e-04
Epoch 012 | Train Loss=0.5657 | Val Loss=0.7160 | Train Acc=0.8260 | Val Acc=0.7288 | Val BAcc=0.5587 | Val Macro-F1=0.5168 | LR=1.00e-04
Epoch 013 | Train Loss=0.5604 | Val Loss=0.7382 | Train Acc=0.8289 | Val Acc=0.7257 | Val BAcc=0.5713 | Val Macro-F1=0.5292 | LR=1.00e-04
  --> 保存最佳模型
Epoch 014 | Train Loss=0.5588 | Val Loss=0.7224 | Train Acc=0.8279 | Val Acc=0.7205 | Val BAcc=0.6193 | Val Macro-F1=0.5338 | LR=1.00e-04
  --> 保存最佳模型
Epoch 015 | Train Loss=0.5522 | Val Loss=0.6993 | Train Acc=0.8301 | Val Acc=0.7502 | Val BAcc=0.6304 | Val Macro-F1=0.5565 | LR=1.00e-04
  --> 保存最佳模型
Epoch 016 | Train Loss=0.5452 | Val Loss=0.7436 | Train Acc=0.8331 | Val Acc=0.7288 | Val BAcc=0.5781 | Val Macro-F1=0.5125 | LR=1.00e-04
Epoch 017 | Train Loss=0.5417 | Val Loss=0.7043 | Train Acc=0.8320 | Val Acc=0.7316 | Val BAcc=0.6119 | Val Macro-F1=0.5486 | LR=1.00e-04
Epoch 018 | Train Loss=0.5406 | Val Loss=0.7636 | Train Acc=0.8351 | Val Acc=0.7046 | Val BAcc=0.5920 | Val Macro-F1=0.5193 | LR=1.00e-04
Epoch 019 | Train Loss=0.5352 | Val Loss=0.7146 | Train Acc=0.8329 | Val Acc=0.7368 | Val BAcc=0.6228 | Val Macro-F1=0.5335 | LR=1.00e-04
Epoch 020 | Train Loss=0.5304 | Val Loss=0.7126 | Train Acc=0.8360 | Val Acc=0.7340 | Val BAcc=0.6132 | Val Macro-F1=0.5444 | LR=1.00e-04
Epoch 021 | Train Loss=0.5246 | Val Loss=0.7312 | Train Acc=0.8369 | Val Acc=0.7398 | Val BAcc=0.6115 | Val Macro-F1=0.5437 | LR=1.00e-04
Epoch 022 | Train Loss=0.5241 | Val Loss=0.7156 | Train Acc=0.8369 | Val Acc=0.7221 | Val BAcc=0.6332 | Val Macro-F1=0.5404 | LR=5.00e-05
Epoch 023 | Train Loss=0.5095 | Val Loss=0.7693 | Train Acc=0.8398 | Val Acc=0.7257 | Val BAcc=0.5988 | Val Macro-F1=0.5322 | LR=5.00e-05
Epoch 024 | Train Loss=0.5022 | Val Loss=0.7490 | Train Acc=0.8448 | Val Acc=0.7346 | Val BAcc=0.6085 | Val Macro-F1=0.5442 | LR=5.00e-05
Epoch 025 | Train Loss=0.5032 | Val Loss=0.7770 | Train Acc=0.8440 | Val Acc=0.7276 | Val BAcc=0.5961 | Val Macro-F1=0.5282 | LR=5.00e-05
Epoch 026 | Train Loss=0.4968 | Val Loss=0.7305 | Train Acc=0.8464 | Val Acc=0.7328 | Val BAcc=0.6009 | Val Macro-F1=0.5441 | LR=5.00e-05
Epoch 027 | Train Loss=0.4986 | Val Loss=0.7618 | Train Acc=0.8458 | Val Acc=0.7264 | Val BAcc=0.6122 | Val Macro-F1=0.5283 | LR=5.00e-05
Epoch 028 | Train Loss=0.4899 | Val Loss=0.7215 | Train Acc=0.8479 | Val Acc=0.7297 | Val BAcc=0.6366 | Val Macro-F1=0.5530 | LR=5.00e-05
Epoch 029 | Train Loss=0.4932 | Val Loss=0.7415 | Train Acc=0.8421 | Val Acc=0.7466 | Val BAcc=0.6020 | Val Macro-F1=0.5407 | LR=2.50e-05
Epoch 030 | Train Loss=0.4802 | Val Loss=0.7562 | Train Acc=0.8493 | Val Acc=0.7270 | Val BAcc=0.6178 | Val Macro-F1=0.5414 | LR=2.50e-05
Epoch 031 | Train Loss=0.4790 | Val Loss=0.7540 | Train Acc=0.8485 | Val Acc=0.7279 | Val BAcc=0.6223 | Val Macro-F1=0.5451 | LR=2.50e-05
Epoch 032 | Train Loss=0.4788 | Val Loss=0.7603 | Train Acc=0.8488 | Val Acc=0.7257 | Val BAcc=0.6226 | Val Macro-F1=0.5432 | LR=2.50e-05
Epoch 033 | Train Loss=0.4730 | Val Loss=0.7507 | Train Acc=0.8521 | Val Acc=0.7270 | Val BAcc=0.6170 | Val Macro-F1=0.5322 | LR=2.50e-05
Epoch 034 | Train Loss=0.4752 | Val Loss=0.7500 | Train Acc=0.8515 | Val Acc=0.7322 | Val BAcc=0.6237 | Val Macro-F1=0.5504 | LR=2.50e-05
Epoch 035 | Train Loss=0.4727 | Val Loss=0.7339 | Train Acc=0.8515 | Val Acc=0.7334 | Val BAcc=0.6337 | Val Macro-F1=0.5581 | LR=2.50e-05
  --> 保存最佳模型
Epoch 036 | Train Loss=0.4708 | Val Loss=0.7460 | Train Acc=0.8518 | Val Acc=0.7398 | Val BAcc=0.6255 | Val Macro-F1=0.5507 | LR=2.50e-05
Epoch 037 | Train Loss=0.4711 | Val Loss=0.7492 | Train Acc=0.8531 | Val Acc=0.7352 | Val BAcc=0.6410 | Val Macro-F1=0.5508 | LR=2.50e-05
Epoch 038 | Train Loss=0.4741 | Val Loss=0.7531 | Train Acc=0.8493 | Val Acc=0.7365 | Val BAcc=0.6356 | Val Macro-F1=0.5544 | LR=2.50e-05
Epoch 039 | Train Loss=0.4718 | Val Loss=0.7495 | Train Acc=0.8515 | Val Acc=0.7337 | Val BAcc=0.6141 | Val Macro-F1=0.5475 | LR=2.50e-05
Epoch 040 | Train Loss=0.4696 | Val Loss=0.7722 | Train Acc=0.8512 | Val Acc=0.7163 | Val BAcc=0.6236 | Val Macro-F1=0.5302 | LR=2.50e-05
Epoch 041 | Train Loss=0.4641 | Val Loss=0.7587 | Train Acc=0.8523 | Val Acc=0.7331 | Val BAcc=0.6251 | Val Macro-F1=0.5468 | LR=2.50e-05
Epoch 042 | Train Loss=0.4691 | Val Loss=0.7559 | Train Acc=0.8527 | Val Acc=0.7291 | Val BAcc=0.6253 | Val Macro-F1=0.5448 | LR=1.25e-05
Epoch 043 | Train Loss=0.4669 | Val Loss=0.7593 | Train Acc=0.8551 | Val Acc=0.7328 | Val BAcc=0.6344 | Val Macro-F1=0.5472 | LR=1.25e-05
Epoch 044 | Train Loss=0.4610 | Val Loss=0.7632 | Train Acc=0.8542 | Val Acc=0.7276 | Val BAcc=0.6286 | Val Macro-F1=0.5419 | LR=1.25e-05
Epoch 045 | Train Loss=0.4601 | Val Loss=0.7671 | Train Acc=0.8562 | Val Acc=0.7276 | Val BAcc=0.6242 | Val Macro-F1=0.5427 | LR=1.25e-05
Epoch 046 | Train Loss=0.4573 | Val Loss=0.7657 | Train Acc=0.8551 | Val Acc=0.7230 | Val BAcc=0.6064 | Val Macro-F1=0.5340 | LR=1.25e-05
Epoch 047 | Train Loss=0.4511 | Val Loss=0.7587 | Train Acc=0.8575 | Val Acc=0.7239 | Val BAcc=0.6380 | Val Macro-F1=0.5462 | LR=1.25e-05
Epoch 048 | Train Loss=0.4571 | Val Loss=0.7538 | Train Acc=0.8541 | Val Acc=0.7251 | Val BAcc=0.6286 | Val Macro-F1=0.5452 | LR=1.25e-05
Epoch 049 | Train Loss=0.4545 | Val Loss=0.7608 | Train Acc=0.8557 | Val Acc=0.7279 | Val BAcc=0.6304 | Val Macro-F1=0.5435 | LR=6.25e-06
Epoch 050 | Train Loss=0.4547 | Val Loss=0.7540 | Train Acc=0.8565 | Val Acc=0.7340 | Val BAcc=0.6360 | Val Macro-F1=0.5516 | LR=6.25e-06
Epoch 051 | Train Loss=0.4523 | Val Loss=0.7617 | Train Acc=0.8537 | Val Acc=0.7337 | Val BAcc=0.6303 | Val Macro-F1=0.5468 | LR=6.25e-06
Epoch 052 | Train Loss=0.4619 | Val Loss=0.7676 | Train Acc=0.8543 | Val Acc=0.7303 | Val BAcc=0.6237 | Val Macro-F1=0.5412 | LR=6.25e-06
Epoch 053 | Train Loss=0.4522 | Val Loss=0.7621 | Train Acc=0.8576 | Val Acc=0.7300 | Val BAcc=0.6268 | Val Macro-F1=0.5469 | LR=6.25e-06
Epoch 054 | Train Loss=0.4514 | Val Loss=0.7655 | Train Acc=0.8567 | Val Acc=0.7257 | Val BAcc=0.6287 | Val Macro-F1=0.5422 | LR=6.25e-06
Epoch 055 | Train Loss=0.4513 | Val Loss=0.7607 | Train Acc=0.8579 | Val Acc=0.7340 | Val BAcc=0.6337 | Val Macro-F1=0.5538 | LR=6.25e-06
Epoch 056 | Train Loss=0.4546 | Val Loss=0.7641 | Train Acc=0.8576 | Val Acc=0.7297 | Val BAcc=0.6265 | Val Macro-F1=0.5430 | LR=3.13e-06
Epoch 057 | Train Loss=0.4502 | Val Loss=0.7577 | Train Acc=0.8582 | Val Acc=0.7334 | Val BAcc=0.6327 | Val Macro-F1=0.5499 | LR=3.13e-06
Epoch 058 | Train Loss=0.4527 | Val Loss=0.7556 | Train Acc=0.8586 | Val Acc=0.7309 | Val BAcc=0.6322 | Val Macro-F1=0.5469 | LR=3.13e-06
Epoch 059 | Train Loss=0.4466 | Val Loss=0.7573 | Train Acc=0.8601 | Val Acc=0.7313 | Val BAcc=0.6331 | Val Macro-F1=0.5464 | LR=3.13e-06
Epoch 060 | Train Loss=0.4486 | Val Loss=0.7591 | Train Acc=0.8604 | Val Acc=0.7303 | Val BAcc=0.6320 | Val Macro-F1=0.5460 | LR=3.13e-06

早停：连续25轮验证集未改善。

最佳Epoch: 35
最佳验证集Macro-F1: 0.5581476496629493
已加载最佳模型。

========== Train ==========
loss: 0.408265
accuracy: 0.869523
balanced_accuracy: 0.771290
macro_f1: 0.730146
weighted_f1: 0.876216
macro_precision: 0.699192
macro_recall: 0.771290

分类报告:
              precision    recall  f1-score   support

         无活性     0.9657    0.9140    0.9392     20052
         低活性     0.4942    0.5865    0.5364      2750
        中高活性     0.6377    0.8133    0.7149      2030

    accuracy                         0.8695     24832
   macro avg     0.6992    0.7713    0.7301     24832
weighted avg     0.8867    0.8695    0.8762     24832

MCC: 0.6419588323112729
Cohen Kappa: 0.6373087121096519

========== Val ==========
loss: 0.733891
accuracy: 0.733395
balanced_accuracy: 0.633686
macro_f1: 0.558148
weighted_f1: 0.765306
macro_precision: 0.530103
macro_recall: 0.633686

分类报告:
              precision    recall  f1-score   support

         无活性     0.9427    0.7795    0.8533      2639
         低活性     0.2167    0.3725    0.2740       349
        中高活性     0.4309    0.7491    0.5471       279

    accuracy                         0.7334      3267
   macro avg     0.5301    0.6337    0.5581      3267
weighted avg     0.8214    0.7334    0.7653      3267

MCC: 0.3992782109943042
Cohen Kappa: 0.377377427533917

========== Test ==========
loss: 0.653193
accuracy: 0.796698
balanced_accuracy: 0.579635
macro_f1: 0.566813
weighted_f1: 0.805378
macro_precision: 0.556772
macro_recall: 0.579635

分类报告:
              precision    recall  f1-score   support

         无活性     0.9237    0.8880    0.9055      2644
         低活性     0.2685    0.3249    0.2940       357
        中高活性     0.4781    0.5259    0.5009       270

    accuracy                         0.7967      3271
   macro avg     0.5568    0.5796    0.5668      3271
weighted avg     0.8154    0.7967    0.8054      3271

MCC: 0.420728855138795
Cohen Kappa: 0.41900982884786486

========== 训练完成 ==========
最佳权重: /data/caoying/softwares/酶R2/enzyme_交接20260609/微调/KRD/31K/model_ECFP4_三分类_酶浓度/best_model_with_conc.pth
结果目录: /data/caoying/softwares/酶R2/enzyme_交接20260609/微调/KRD/31K/model_ECFP4_三分类_酶浓度
