Early stopping at epoch 32; best epoch=17

Best model: /data/caoying/softwares/酶R2/enzyme_交接20260609/微调/KRD/13K/重新训练/model_无浓度/model_Activity_regression_v2/best_model.pth | best epoch=17 | best val logMAE=0.085676

Loaded best checkpoint from epoch 17

========== FINAL TRAIN ==========
Samples          : 11040
Zero samples     : 7596 (68.80%)
Non-zero samples : 3444

[All samples | original Activity]
               mse: 1.494907
              rmse: 1.222664
               mae: 0.195406
                r2: 0.189135
           pearson: 0.590879
          spearman: 0.621111
              bias: -0.157016

[All samples | log1p(Activity)]
           log_mse: 0.059135
          log_rmse: 0.243176
           log_mae: 0.077750
            log_r2: 0.406624

[Zero samples]
          zero_mae: 0.012340

[Non-zero samples]
       nonzero_mae: 0.599173
      nonzero_rmse: 2.187935
        nonzero_r2: 0.137401
   nonzero_pearson: 0.565026
  nonzero_spearman: 0.583751

========== FINAL VALIDATION ==========
Samples          : 1344
Zero samples     : 945 (70.31%)
Non-zero samples : 399

[All samples | original Activity]
               mse: 0.725101
              rmse: 0.851529
               mae: 0.168394
                r2: 0.212121
           pearson: 0.513722
          spearman: 0.550756
              bias: -0.109621

[All samples | log1p(Activity)]
           log_mse: 0.051703
          log_rmse: 0.227383
           log_mae: 0.085676
            log_r2: 0.383930

[Zero samples]
          zero_mae: 0.026666

[Non-zero samples]
       nonzero_mae: 0.504064
      nonzero_rmse: 1.552561
        nonzero_r2: 0.138717
   nonzero_pearson: 0.491690
  nonzero_spearman: 0.522013

========== FINAL TEST ==========
Samples          : 1440
Zero samples     : 965 (67.01%)
Non-zero samples : 475

[All samples | original Activity]
               mse: 0.999130
              rmse: 0.999565
               mae: 0.186014
                r2: 0.212667
           pearson: 0.652514
          spearman: 0.516153
              bias: -0.141903

[All samples | log1p(Activity)]
           log_mse: 0.060344
          log_rmse: 0.245650
           log_mae: 0.082465
            log_r2: 0.337142

[Zero samples]
          zero_mae: 0.017556

[Non-zero samples]
       nonzero_mae: 0.528248
      nonzero_rmse: 1.738753
        nonzero_r2: 0.160207
   nonzero_pearson: 0.639617
  nonzero_spearman: 0.511098

All outputs saved to: /data/caoying/softwares/酶R2/enzyme_交接20260609/微调/KRD/13K/重新训练/model_无浓度/model_Activity_regression_v2
