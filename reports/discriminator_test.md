# Real-vs-Fake Block Classifier Test (64 s Blocks)

- **Classifier**: `HistGradientBoostingClassifier` (default settings), `GroupKFold` by trading day (5 folds), balanced labels (4000 real + 4000 fake blocks per evaluation).
- **Interpretation**: accuracy near 50% / ROC-AUC near 0.50 means blocks are indistinguishable; ROC-AUC above ~0.70 means fakes are easy to spot. The key reference is LOB GAN vs k-NN (`k = 50`).

## 1. Summary — LOB GAN vs k-NN Across Step Sizes

| Step Size | Period | Model | Seeds | Accuracy (mean ± fold std) | ROC-AUC (mean ± fold std) | Top Giveaway Feature |
| --- | --- | --- | ---: | ---: | ---: | --- |
| 2s | June test | LOB GAN (mean ± seed std) | 3 | 91.74% ± 1.56% | 0.9765 ± 0.0072 | `ask_vol_10_std` |
| 2s | June test | LOB GAN s42 | 1 | 93.44% ± 0.77% | 0.9841 ± 0.0032 | `ask_vol_10_std` |
| 2s | June test | LOB GAN s43 | 1 | 91.41% ± 1.18% | 0.9756 ± 0.0055 | `ask_vol_9_std` |
| 2s | June test | LOB GAN s44 | 1 | 90.37% ± 1.49% | 0.9698 ± 0.0071 | `ask_dv_corr_9_10` |
| 2s | June test | k-NN (k=50) | 1 | 99.80% ± 0.12% | 1.0000 ± 0.0000 | `ask_dv_corr_9_10` |
| 2s | April stress | LOB GAN (mean ± seed std) | 3 | 93.69% ± 0.96% | 0.9846 ± 0.0035 | `flow_n_upd_std` |
| 2s | April stress | LOB GAN s42 | 1 | 94.78% ± 2.47% | 0.9885 ± 0.0075 | `flow_n_upd_std` |
| 2s | April stress | LOB GAN s43 | 1 | 93.32% ± 3.00% | 0.9839 ± 0.0097 | `bid_vol_1_mean` |
| 2s | April stress | LOB GAN s44 | 1 | 92.97% ± 3.11% | 0.9815 ± 0.0114 | `bid_vol_10_std` |
| 2s | April stress | k-NN (k=50) | 1 | 99.76% ± 0.31% | 1.0000 ± 0.0000 | `bid_vol_10_mean` |
| 1s | June test | LOB GAN s42 | 1 | 94.54% ± 1.69% | 0.9900 ± 0.0058 | `ask_vol_10_std` |
| 1s | June test | k-NN (k=50) | 1 | 99.93% ± 0.08% | 1.0000 ± 0.0000 | `bid_dv_corr_2_3` |
| 1s | April stress | LOB GAN s42 | 1 | 95.31% ± 2.69% | 0.9896 ± 0.0085 | `ask_vol_10_mean` |
| 1s | April stress | k-NN (k=50) | 1 | 99.88% ± 0.19% | 1.0000 ± 0.0000 | `ask_vol_4_std` |
| 0p5s | June test | LOB GAN s42 | 1 | 96.98% ± 1.11% | 0.9965 ± 0.0020 | `ask_vol_10_std` |
| 0p5s | June test | k-NN (k=50) | 1 | 99.97% ± 0.04% | 1.0000 ± 0.0000 | `bid_dv_corr_6_7` |
| 0p5s | April stress | LOB GAN s42 | 1 | 96.74% ± 1.09% | 0.9956 ± 0.0021 | `bid_vol_10_std` |
| 0p5s | April stress | k-NN (k=50) | 1 | 99.93% ± 0.11% | 1.0000 ± 0.0000 | `bid_dv_corr_9_10` |

## 2. Top 5 Giveaway Features (Held-Out Permutation Δ ROC-AUC)

### 2s — June test

| Rank | LOB GAN Feature | GAN ΔAUC (mean ± fold std) | k-NN Feature | k-NN ΔAUC (mean ± fold std) |
| ---: | --- | ---: | --- | ---: |
| 1 | `ask_dv_corr_9_10` | 0.0257 ± 0.0040 | `ask_dv_corr_9_10` | 0.0005 ± 0.0004 |
| 2 | `dm_std` | 0.0252 ± 0.0033 | `ask_dv_corr_2_3` | 0.0003 ± 0.0005 |
| 3 | `ask_vol_10_std` | 0.0252 ± 0.0054 | `ask_vol_10_std` | 0.0002 ± 0.0003 |
| 4 | `ask_vol_9_std` | 0.0248 ± 0.0017 | `ask_dv_corr_8_9` | 0.0002 ± 0.0002 |
| 5 | `bid_vol_9_std` | 0.0171 ± 0.0024 | `ask_vol_8_std` | 0.0002 ± 0.0002 |

### 2s — April stress

| Rank | LOB GAN Feature | GAN ΔAUC (mean ± fold std) | k-NN Feature | k-NN ΔAUC (mean ± fold std) |
| ---: | --- | ---: | --- | ---: |
| 1 | `bid_vol_10_std` | 0.0141 ± 0.0080 | `bid_vol_10_mean` | 0.0071 ± 0.0107 |
| 2 | `flow_n_upd_std` | 0.0119 ± 0.0057 | `ask_vol_4_std` | 0.0001 ± 0.0003 |
| 3 | `bid_vol_1_mean` | 0.0103 ± 0.0043 | `bid_dv_corr_7_8` | 0.0001 ± 0.0002 |
| 4 | `flow_ofi_10_std` | 0.0079 ± 0.0063 | `bid_dv_corr_9_10` | 0.0001 ± 0.0002 |
| 5 | `ask_vol_4_std` | 0.0074 ± 0.0050 | `ask_dv_corr_3_4` | 0.0001 ± 0.0002 |

### 1s — June test

| Rank | LOB GAN Feature | GAN ΔAUC (mean ± fold std) | k-NN Feature | k-NN ΔAUC (mean ± fold std) |
| ---: | --- | ---: | --- | ---: |
| 1 | `ask_vol_10_std` | 0.0168 ± 0.0036 | `bid_dv_corr_2_3` | 0.0003 ± 0.0004 |
| 2 | `bid_vol_9_std` | 0.0154 ± 0.0039 | `ask_vol_8_std` | 0.0001 ± 0.0002 |
| 3 | `ask_vol_9_std` | 0.0132 ± 0.0024 | `ask_dv_corr_9_10` | 0.0001 ± 0.0002 |
| 4 | `ask_dv_corr_9_10` | 0.0097 ± 0.0028 | `ask_vol_9_std` | 0.0001 ± 0.0002 |
| 5 | `dm_std` | 0.0069 ± 0.0014 | `ask_vol_4_std` | 0.0001 ± 0.0002 |

### 1s — April stress

| Rank | LOB GAN Feature | GAN ΔAUC (mean ± fold std) | k-NN Feature | k-NN ΔAUC (mean ± fold std) |
| ---: | --- | ---: | --- | ---: |
| 1 | `ask_vol_10_mean` | 0.0100 ± 0.0115 | `ask_vol_4_std` | 0.0002 ± 0.0004 |
| 2 | `flow_n_upd_std` | 0.0097 ± 0.0064 | `ask_dv_corr_8_9` | 0.0001 ± 0.0001 |
| 3 | `ask_vol_4_std` | 0.0090 ± 0.0060 | `bid_dv_corr_3_4` | 0.0001 ± 0.0001 |
| 4 | `bid_vol_10_std` | 0.0081 ± 0.0050 | `bid_vol_10_mean` | 0.0001 ± 0.0001 |
| 5 | `ask_vol_9_std` | 0.0038 ± 0.0029 | `bid_dv_corr_9_10` | 0.0000 ± 0.0001 |

### 0p5s — June test

| Rank | LOB GAN Feature | GAN ΔAUC (mean ± fold std) | k-NN Feature | k-NN ΔAUC (mean ± fold std) |
| ---: | --- | ---: | --- | ---: |
| 1 | `ask_vol_10_std` | 0.0148 ± 0.0070 | `bid_dv_corr_6_7` | 0.0002 ± 0.0002 |
| 2 | `bid_vol_9_std` | 0.0145 ± 0.0043 | `bid_dv_corr_2_3` | 0.0001 ± 0.0002 |
| 3 | `ask_vol_9_std` | 0.0090 ± 0.0026 | `ask_vol_9_std` | 0.0001 ± 0.0002 |
| 4 | `bid_vol_8_std` | 0.0037 ± 0.0016 | `ask_dv_corr_8_9` | 0.0001 ± 0.0001 |
| 5 | `bid_vol_5_std` | 0.0034 ± 0.0011 | `bid_vol_9_std` | 0.0001 ± 0.0002 |

### 0p5s — April stress

| Rank | LOB GAN Feature | GAN ΔAUC (mean ± fold std) | k-NN Feature | k-NN ΔAUC (mean ± fold std) |
| ---: | --- | ---: | --- | ---: |
| 1 | `bid_vol_10_std` | 0.0086 ± 0.0034 | `bid_dv_corr_9_10` | 0.0001 ± 0.0001 |
| 2 | `ask_vol_4_std` | 0.0054 ± 0.0038 | `bid_dv_corr_3_4` | 0.0000 ± 0.0001 |
| 3 | `ask_vol_10_std` | 0.0049 ± 0.0008 | `ask_dv_corr_9_10` | 0.0000 ± 0.0000 |
| 4 | `flow_n_upd_std` | 0.0048 ± 0.0022 | `ask_dv_corr_3_4` | 0.0000 ± 0.0000 |
| 5 | `bid_vol_4_std` | 0.0032 ± 0.0022 | `ask_dv_corr_8_9` | 0.0000 ± 0.0000 |
