# LOB GAN Evaluation — Split A (2s)

- **Config**: `sample6m_2s_cn0p05_flowfix_gapz`
- **Run**: `sample6m_2s_cn0p05_flowfix_gapz_splitA_s42_20261208_232438` (`best.pt`, step `40,000`, val score `0.1319`, seed `42`)
- **Parameters**: 2,331,310 (history GRU 67,200, G 1,339,949, D 924,161)
- **Simulation speed**: 1.27 ms / 64 s block (~0.54 s / full session batched)

## 1. Baselines vs LOB GAN — Validation & Test One-Step Realism

| Model | Val Score | Val `dm` KS | Val `spread` KS | Test `dm` KS | Test `spread` KS | Test `dv_a1` KS | `P(dm=0)` Gen (Real) | `dv` Adj Corr | Rollout Proj % | Rollout Invalid % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Persistence | 0.7483 | 0.0621 | **0.0006** | 0.0614 | **0.0007** | 0.4592 | 1.000 (0.877) | +0.002 (-0.301) | **0.00%** | 0.1% |
| Gaussian VAR(1) | 0.4100 | 0.0499 | 0.0130 | 0.0561 | 0.0158 | 0.1840 | 0.787 (0.877) | -0.278 (-0.301) | 1.19% | 0.9% |
| k-NN (k=50) | **0.1273** | 0.0101 | 0.0080 | 0.0105 | 0.0031 | 0.1925 | 0.884 (0.877) | +0.251 (-0.301) | 0.01% | **0.0%** |
| LOB GAN (sample6m_2s_cn0p05_flowfix_gapz, step 40,000) | 0.1319 | **0.0042** | 0.0087 | **0.0071** | 0.0085 | **0.0626** | **0.873** (0.877) | **-0.298** (-0.301) | 0.52% | 14.5% |

## 2. Baselines vs LOB GAN — Test 64 s Block Realism & Forecasting (June)

| Model | Price KS | Price W1 | Price KL | Price JS | Vol KS | Vol W1 | Vol KL | Vol JS | 64s Ret KS | `|r|` ACF MAE | CRPS 2s / 10s / 60s | Cov80 2s / 10s / 60s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Persistence | 0.1725 | 0.4429 | 5.1548 | 0.1485 | **0.0353** | **2.18** | 0.2262 | 0.0340 | 0.3500 | 0.0459 | 0.105 / 0.425 / 0.902 | **0.885** / 0.605 / 0.370 |
| Gaussian VAR(1) | 0.0841 | 0.3091 | 0.1147 | 0.0267 | 0.0643 | 10.78 | 0.0589 | 0.0120 | 0.1289 | 0.0447 | 0.099 / 0.350 / 0.777 | 0.975 / 0.965 / 0.980 |
| k-NN (k=50) | **0.0158** | **0.0377** | **0.0042** | **0.0011** | 0.0853 | 13.08 | 0.1649 | 0.0285 | **0.0362** | **0.0227** | **0.092** / 0.339 / **0.688** | 0.925 / **0.915** / 0.920 |
| LOB GAN (sample6m_2s_cn0p05_flowfix_gapz, step 40,000) | 0.0252 | 0.0739 | 0.0104 | 0.0028 | 0.0547 | 8.35 | **0.0264** | **0.0068** | 0.0443 | 0.0262 | 0.093 / **0.328** / 0.708 | 0.945 / 0.925 / **0.910** |

_LOB GAN 95% bootstrap CIs (over test contexts): Price KS = 0.0252 [0.0222, 0.0329], Volume KS = 0.0547 [0.0538, 0.0582]._

## 3. Long-Horizon Stability — Test (June)

| Horizon | Final-64s Price KS | Final-64s Vol KS | Horizon Ret KS | Horizon Ret Std (Gen / Real) | Depth Drift (End/Start) | Spread Drift (End/Start) | Proj % | Blow-up / Collapse |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64s | 0.0252 | 0.0547 | 0.0443 | 1.83 / 1.53 | 0.978 | 1.015 | 0.52% | 0 / 7 (of 40000) |
| 5min | 0.0778 | 0.2478 | 0.1375 | 4.88 / 3.19 | 0.909 | 1.027 | 0.66% | 0 / 12 (of 4000) |
| 30min | 0.2528 | 0.4742 | 0.4233 | 39.81 / 7.32 | 0.659 | 1.403 | 5.03% | 0 / 717 (of 4000) |
| 1h | 0.3326 | 0.5910 | 0.4605 | 79.47 / 10.13 | 0.546 | 1.607 | 9.32% | 0 / 1151 (of 4000) |

## 4. April Stress Test (2025-03-31 to 2025-04-17) vs Test (June)

| Period | 1-Step `dm` KS | 1-Step `sp` KS | `P(dm=0)` Gen (Real) | 64s Price KS | 64s Vol KS | 64s CRPS 60s (Cov80) | 30m Final Price KS | 30m Depth Drift | 30m Spread Drift | Real 64s RV Med (Train Pct) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Test (June) | 0.0071 | 0.0085 | 0.873 (0.877) | 0.0252 | 0.0547 | 0.708 (0.910) | 0.2528 | 0.659 | 1.403 | 1.73 (48.6%) |
| Stress (April) | 0.0327 | 0.0204 | 0.580 (0.609) | 0.0924 | 0.2046 | 2.457 (0.870) | 0.3624 | 0.524 | 1.621 | 3.46 (94.3%) |

## 5. Extra Realism Checks

_Stylized facts computed on `1h` long rollouts (June test, April stress on `30min` rollouts); VSTOXX correlations computed on 64 s block rollouts._

### 5.1 Signature Plot (Realised Variance per Second)

| Interval | Test Real RV/s | Test Gen RV/s | Test Ratio (Gen/Real) | April Real RV/s | April Gen RV/s | April Ratio (Gen/Real) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2s | 0.05598 | 1.07671 | 19.234 | 0.35316 | 2.11072 | 5.977 |
| 4s | 0.04999 | 1.06286 | 21.263 | 0.34689 | 2.10682 | 6.073 |
| 10s | 0.04334 | 1.06246 | 24.514 | 0.35041 | 2.13861 | 6.103 |
| 30s | 0.03728 | 1.10855 | 29.735 | 0.36140 | 2.30394 | 6.375 |
| 60s | 0.03485 | 1.15627 | 33.180 | 0.38638 | 2.51950 | 6.521 |
| 120s | 0.03310 | 1.22228 | 36.929 | 0.42382 | 2.86615 | 6.763 |
| 300s | 0.03026 | 1.34309 | 44.379 | 0.44491 | 3.75639 | 8.443 |

_Test intervals inside the 0.80–1.25 ratio band: 0/7._

### 5.2 Average Book Shape & Level-1 Queue (Test)

- **Level-1 queue**: KS = `0.4037`, W1 = `94.99` lots; L1 queue p10/p50/p90 real = 51/174/311, gen = 1/60/202 lots
- **April Level-1 queue**: KS = `0.4021`, W1 = `46.20` lots

| Level | Bid Real (lots) | Bid Gen (lots) | Bid Gen/Real | Ask Real (lots) | Ask Gen (lots) | Ask Gen/Real |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| L1 | 181.4 | 87.0 | 0.480 | 175.8 | 80.3 | 0.457 |
| L2 | 364.9 | 169.1 | 0.464 | 361.3 | 159.9 | 0.442 |
| L3 | 373.0 | 192.2 | 0.515 | 372.1 | 181.7 | 0.488 |
| L4 | 348.0 | 183.8 | 0.528 | 351.0 | 170.8 | 0.487 |
| L5 | 331.0 | 188.3 | 0.569 | 330.6 | 175.6 | 0.531 |
| L6 | 317.8 | 189.8 | 0.597 | 313.0 | 184.7 | 0.590 |
| L7 | 301.6 | 205.3 | 0.681 | 299.9 | 196.3 | 0.654 |
| L8 | 283.3 | 223.7 | 0.790 | 280.4 | 261.0 | 0.931 |
| L9 | 278.7 | 226.6 | 0.813 | 277.4 | 313.3 | 1.130 |
| L10 | 279.6 | 226.8 | 0.811 | 272.3 | 441.7 | 1.622 |

### 5.3 Intraday Seasonality (Test, UTC Buckets)

| UTC Bucket | Vol RMS Real | Vol RMS Gen | Spread Real | Spread Gen | Depth Real (lots) | Depth Gen (lots) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 07:30-09:30 | 0.3462 | 1.6590 | 1.0204 | 1.5692 | 5367.4 | 3382.9 |
| 09:30-11:30 | 0.2955 | 1.4896 | 1.0160 | 1.4474 | 5992.1 | 3961.3 |
| 11:30-13:30 | 0.3233 | 1.3704 | 1.0186 | 1.3581 | 6144.0 | 4350.1 |
| 13:30-15:00 | 0.3958 | 1.3271 | 1.0135 | 1.3208 | 7106.4 | 4570.0 |

### 5.4 VSTOXX Cross-Market Link (64 s Blocks)

| Period | Valid Starts | Spearman(VSTOXX, 64s RV) Real | Spearman(VSTOXX, 64s RV) Gen | Spearman(VSTOXX, Spread) Real | Spearman(VSTOXX, Spread) Gen |
| --- | ---: | ---: | ---: | ---: | ---: |
| Test (June) | 1900 | +0.195 | +0.385 | +0.151 | +0.251 |
| Stress (April) | 1904 | +0.664 | +0.885 | +0.389 | +0.881 |
