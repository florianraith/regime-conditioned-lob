# LOB GAN Evaluation — Split B0 (2s)

- **Config**: `sample6m_2s_markov_cn0p05`
- **Run**: `sample6m_2s_markov_cn0p05_splitB0_s42_20261201_222708` (`best.pt`, step `76,000`, val score `0.1620`, seed `42`)
- **Parameters**: 2,165,806 (history GRU 0, G 1,307,181, D 858,625)
- **Simulation speed**: 0.23 ms / 64 s block (~0.10 s / full session batched)

## 1. Baselines vs LOB GAN — Validation & Test One-Step Realism

| Model | Val Score | Val `dm` KS | Val `spread` KS | Test `dm` KS | Test `spread` KS | Test `dv_a1` KS | `P(dm=0)` Gen (Real) | `dv` Adj Corr | Rollout Proj % | Rollout Invalid % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Persistence | 0.7338 | 0.0704 | **0.0006** | 0.1203 | **0.0015** | 0.4741 | 1.000 (0.763) | -0.001 (-0.320) | 0.01% | 0.2% |
| Gaussian VAR(1) | 0.2693 | 0.0130 | 0.0146 | 0.0374 | 0.0270 | 0.0978 | 0.832 (0.763) | -0.246 (-0.320) | 1.11% | 1.4% |
| k-NN (k=50) | **0.1289** | 0.0124 | 0.0037 | **0.0217** | 0.0099 | 0.1436 | **0.791** (0.763) | +0.227 (-0.320) | **0.00%** | **0.0%** |
| LOB GAN (sample6m_2s_markov_cn0p05, step 76,000) | 0.1620 | **0.0045** | 0.0019 | 0.0279 | 0.0052 | **0.0634** | 0.714 (0.763) | **-0.249** (-0.320) | 1.19% | 31.0% |

## 2. Baselines vs LOB GAN — Test 64 s Block Realism & Forecasting (June)

| Model | Price KS | Price W1 | Price KL | Price JS | Vol KS | Vol W1 | Vol KL | Vol JS | 64s Ret KS | `|r|` ACF MAE | CRPS 2s / 10s / 60s | Cov80 2s / 10s / 60s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Persistence | 0.2447 | 0.7514 | 6.9974 | 0.2172 | **0.0328** | **4.43** | 0.6302 | 0.0570 | 0.4420 | 0.0779 | 0.215 / 0.693 / 1.670 | **0.780** / 0.465 / 0.195 |
| Gaussian VAR(1) | 0.0540 | 0.1869 | 0.0999 | 0.0115 | 0.0574 | 12.18 | **0.0541** | **0.0100** | 0.0563 | 0.0765 | 0.182 / 0.547 / **1.247** | 0.905 / 0.860 / **0.810** |
| k-NN (k=50) | 0.0421 | **0.1308** | 0.0168 | 0.0040 | 0.3114 | 64.51 | 0.3881 | 0.0900 | **0.0543** | 0.0338 | 0.175 / 0.533 / 1.260 | 0.940 / **0.850** / 0.835 |
| LOB GAN (sample6m_2s_markov_cn0p05, step 76,000) | **0.0358** | 0.1412 | **0.0125** | **0.0033** | 0.1131 | 21.82 | 0.0763 | 0.0194 | 0.0665 | **0.0104** | **0.174** / **0.518** / 1.261 | 0.960 / 0.875 / 0.895 |

_LOB GAN 95% bootstrap CIs (over test contexts): Price KS = 0.0358 [0.0288, 0.0531], Volume KS = 0.1131 [0.1022, 0.1232]._

## 3. Long-Horizon Stability — Test (June)

| Horizon | Final-64s Price KS | Final-64s Vol KS | Horizon Ret KS | Horizon Ret Std (Gen / Real) | Depth Drift (End/Start) | Spread Drift (End/Start) | Proj % | Blow-up / Collapse |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64s | 0.0358 | 0.1131 | 0.0665 | 2.70 / 2.46 | 0.957 | 1.006 | 1.19% | 0 / 0 (of 4000) |
| 5min | 0.0639 | 0.2946 | 0.1113 | 7.56 / 5.61 | 0.868 | 1.026 | 1.42% | 0 / 12 (of 800) |
| 30min | 0.0892 | 0.2531 | 0.2012 | 28.67 / 11.38 | 0.950 | 1.021 | 1.57% | 0 / 16 (of 800) |
| 1h | 0.1401 | 0.2887 | 0.3337 | 51.24 / 15.89 | 0.950 | 1.031 | 1.54% | 0 / 11 (of 800) |

## 5. Extra Realism Checks

_Stylized facts computed on `1h` long rollouts (June test); VSTOXX correlations computed on 64 s block rollouts._

### 5.1 Signature Plot (Realised Variance per Second)

| Interval | Test Real RV/s | Test Gen RV/s | Ratio (Gen/Real) |
| --- | ---: | ---: | ---: |
| 2s | 0.11748 | 0.27234 | 2.318 |
| 4s | 0.10324 | 0.24711 | 2.393 |
| 10s | 0.09005 | 0.23275 | 2.585 |
| 30s | 0.08309 | 0.23001 | 2.768 |
| 60s | 0.07955 | 0.23796 | 2.991 |
| 120s | 0.07640 | 0.25374 | 3.321 |
| 300s | 0.07236 | 0.29190 | 4.034 |

_Test intervals inside the 0.80–1.25 ratio band: 0/7._

### 5.2 Average Book Shape & Level-1 Queue (Test)

- **Level-1 queue**: KS = `0.1187`, W1 = `30.08` lots; L1 queue p10/p50/p90 real = 38/148/337, gen = 25/118/289 lots

| Level | Bid Real (lots) | Bid Gen (lots) | Bid Gen/Real | Ask Real (lots) | Ask Gen (lots) | Ask Gen/Real |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| L1 | 169.7 | 132.2 | 0.779 | 172.5 | 149.8 | 0.869 |
| L2 | 389.6 | 323.6 | 0.831 | 392.8 | 282.3 | 0.719 |
| L3 | 427.1 | 353.6 | 0.828 | 423.8 | 310.0 | 0.732 |
| L4 | 418.8 | 351.3 | 0.839 | 420.5 | 318.1 | 0.756 |
| L5 | 417.3 | 396.2 | 0.949 | 417.8 | 359.8 | 0.861 |
| L6 | 402.7 | 383.7 | 0.953 | 400.5 | 352.3 | 0.880 |
| L7 | 386.7 | 371.2 | 0.960 | 385.1 | 347.5 | 0.902 |
| L8 | 383.8 | 418.0 | 1.089 | 383.4 | 404.4 | 1.055 |
| L9 | 400.6 | 417.5 | 1.042 | 400.8 | 394.0 | 0.983 |
| L10 | 417.5 | 402.9 | 0.965 | 418.2 | 388.4 | 0.929 |

### 5.3 Intraday Seasonality (Test, UTC Buckets)

| UTC Bucket | Vol RMS Real | Vol RMS Gen | Spread Real | Spread Gen | Depth Real (lots) | Depth Gen (lots) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 07:30-09:30 | 0.5555 | 0.6717 | 1.0306 | 1.0357 | 6692.6 | 6015.9 |
| 09:30-11:30 | 0.4488 | 0.7028 | 1.0215 | 1.0423 | 7713.0 | 7222.5 |
| 11:30-13:30 | 0.4275 | 0.7742 | 1.0300 | 1.0707 | 7904.5 | 7077.2 |
| 13:30-15:00 | 0.5411 | 0.8194 | 1.0378 | 1.1005 | 8218.3 | 6869.4 |

### 5.4 VSTOXX Cross-Market Link (64 s Blocks)

| Period | Valid Starts | Spearman(VSTOXX, 64s RV) Real | Spearman(VSTOXX, 64s RV) Gen | Spearman(VSTOXX, Spread) Real | Spearman(VSTOXX, Spread) Gen |
| --- | ---: | ---: | ---: | ---: | ---: |
| Test (June) | 489 | +0.391 | +0.769 | -0.015 | +0.538 |
