# LOB GAN Evaluation — Split A (2s)

- **Config**: `sample6m_2s_cn0p05_flowfix_gapz`
- **Run**: `sample6m_2s_cn0p05_flowfix_gapz_splitA_s44_20261209_211522` (`best.pt`, step `12,000`, val score `0.2175`, seed `44`)
- **Parameters**: 2,331,310 (history GRU 67,200, G 1,339,949, D 924,161)
- **Simulation speed**: 1.28 ms / 64 s block (~0.54 s / full session batched)

## 1. Baselines vs LOB GAN — Validation & Test One-Step Realism

| Model | Val Score | Val `dm` KS | Val `spread` KS | Test `dm` KS | Test `spread` KS | Test `dv_a1` KS | `P(dm=0)` Gen (Real) | `dv` Adj Corr | Rollout Proj % | Rollout Invalid % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Persistence | 0.7483 | 0.0621 | **0.0006** | 0.0614 | **0.0007** | 0.4592 | 1.000 (0.877) | +0.002 (-0.301) | **0.00%** | 0.1% |
| Gaussian VAR(1) | 0.4100 | 0.0499 | 0.0130 | 0.0561 | 0.0158 | 0.1840 | 0.787 (0.877) | -0.278 (-0.301) | 1.19% | 0.9% |
| k-NN (k=50) | **0.1273** | 0.0101 | 0.0080 | **0.0105** | 0.0031 | 0.1925 | **0.884** (0.877) | +0.251 (-0.301) | 0.01% | **0.0%** |
| LOB GAN (sample6m_2s_cn0p05_flowfix_gapz, step 12,000) | 0.2175 | **0.0087** | 0.0162 | 0.0107 | 0.0168 | **0.0922** | 0.866 (0.877) | **-0.285** (-0.301) | 0.88% | 19.0% |

## 2. Baselines vs LOB GAN — Test 64 s Block Realism & Forecasting (June)

| Model | Price KS | Price W1 | Price KL | Price JS | Vol KS | Vol W1 | Vol KL | Vol JS | 64s Ret KS | `|r|` ACF MAE | CRPS 2s / 10s / 60s | Cov80 2s / 10s / 60s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Persistence | 0.1725 | 0.4429 | 5.1548 | 0.1485 | **0.0353** | **2.18** | 0.2262 | 0.0340 | 0.3500 | 0.0459 | 0.105 / 0.425 / 0.902 | **0.885** / 0.605 / 0.370 |
| Gaussian VAR(1) | 0.0841 | 0.3091 | 0.1147 | 0.0267 | 0.0643 | 10.78 | 0.0589 | 0.0120 | 0.1289 | 0.0447 | 0.099 / 0.350 / 0.777 | 0.975 / 0.965 / 0.980 |
| k-NN (k=50) | **0.0158** | **0.0377** | **0.0042** | **0.0011** | 0.0853 | 13.08 | 0.1649 | 0.0285 | **0.0362** | 0.0227 | **0.092** / 0.339 / **0.688** | 0.925 / **0.915** / 0.920 |
| LOB GAN (sample6m_2s_cn0p05_flowfix_gapz, step 12,000) | 0.0377 | 0.0842 | 0.0211 | 0.0058 | 0.0467 | 7.76 | **0.0315** | **0.0074** | 0.0635 | **0.0039** | 0.093 / **0.331** / 0.728 | 0.930 / 0.920 / **0.915** |

_LOB GAN 95% bootstrap CIs (over test contexts): Price KS = 0.0377 [0.0343, 0.0454], Volume KS = 0.0467 [0.0450, 0.0499]._

## 3. Long-Horizon Stability — Test (June)

| Horizon | Final-64s Price KS | Final-64s Vol KS | Horizon Ret KS | Horizon Ret Std (Gen / Real) | Depth Drift (End/Start) | Spread Drift (End/Start) | Proj % | Blow-up / Collapse |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64s | 0.0377 | 0.0467 | 0.0635 | 1.73 / 1.53 | 0.989 | 1.041 | 0.88% | 0 / 23 (of 40000) |
| 5min | 0.1111 | 0.1976 | 0.1970 | 4.61 / 3.19 | 0.896 | 1.120 | 1.14% | 0 / 102 (of 4000) |
| 30min | 0.1704 | 0.2890 | 0.5300 | 20.10 / 7.32 | 0.836 | 1.123 | 1.55% | 0 / 133 (of 4000) |
| 1h | 0.1885 | 0.3079 | 0.6535 | 30.42 / 10.13 | 0.854 | 1.115 | 1.62% | 0 / 108 (of 4000) |

## 4. April Stress Test (2025-03-31 to 2025-04-17) vs Test (June)

| Period | 1-Step `dm` KS | 1-Step `sp` KS | `P(dm=0)` Gen (Real) | 64s Price KS | 64s Vol KS | 64s CRPS 60s (Cov80) | 30m Final Price KS | 30m Depth Drift | 30m Spread Drift | Real 64s RV Med (Train Pct) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Test (June) | 0.0107 | 0.0168 | 0.866 (0.877) | 0.0377 | 0.0467 | 0.728 (0.915) | 0.1704 | 0.836 | 1.123 | 1.73 (48.6%) |
| Stress (April) | 0.0265 | 0.0113 | 0.627 (0.609) | 0.0465 | 0.1512 | 2.177 (0.840) | 0.0741 | 1.166 | 1.034 | 3.46 (94.3%) |

## 5. Extra Realism Checks

_Stylized facts computed on `1h` long rollouts (June test, April stress on `30min` rollouts); VSTOXX correlations computed on 64 s block rollouts._

### 5.1 Signature Plot (Realised Variance per Second)

| Interval | Test Real RV/s | Test Gen RV/s | Test Ratio (Gen/Real) | April Real RV/s | April Gen RV/s | April Ratio (Gen/Real) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2s | 0.05598 | 0.21645 | 3.867 | 0.35316 | 0.41739 | 1.182 |
| 4s | 0.04999 | 0.20986 | 4.198 | 0.34689 | 0.41433 | 1.194 |
| 10s | 0.04334 | 0.20713 | 4.779 | 0.35041 | 0.41272 | 1.178 |
| 30s | 0.03728 | 0.21201 | 5.687 | 0.36140 | 0.41935 | 1.160 |
| 60s | 0.03485 | 0.22274 | 6.392 | 0.38638 | 0.43432 | 1.124 |
| 120s | 0.03310 | 0.24117 | 7.287 | 0.42382 | 0.45749 | 1.079 |
| 300s | 0.03026 | 0.27539 | 9.100 | 0.44491 | 0.49747 | 1.118 |

_Test intervals inside the 0.80–1.25 ratio band: 0/7._

### 5.2 Average Book Shape & Level-1 Queue (Test)

- **Level-1 queue**: KS = `0.2727`, W1 = `60.10` lots; L1 queue p10/p50/p90 real = 51/174/311, gen = 10/95/260 lots
- **April Level-1 queue**: KS = `0.1142`, W1 = `7.96` lots

| Level | Bid Real (lots) | Bid Gen (lots) | Bid Gen/Real | Ask Real (lots) | Ask Gen (lots) | Ask Gen/Real |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| L1 | 181.4 | 110.5 | 0.609 | 175.8 | 126.5 | 0.719 |
| L2 | 364.9 | 246.8 | 0.677 | 361.3 | 266.4 | 0.737 |
| L3 | 373.0 | 263.7 | 0.707 | 372.1 | 300.4 | 0.807 |
| L4 | 348.0 | 244.0 | 0.701 | 351.0 | 303.5 | 0.865 |
| L5 | 331.0 | 228.2 | 0.690 | 330.6 | 292.8 | 0.886 |
| L6 | 317.8 | 233.1 | 0.733 | 313.0 | 295.3 | 0.943 |
| L7 | 301.6 | 242.3 | 0.803 | 299.9 | 298.0 | 0.994 |
| L8 | 283.3 | 232.6 | 0.821 | 280.4 | 274.0 | 0.977 |
| L9 | 278.7 | 254.2 | 0.912 | 277.4 | 264.1 | 0.952 |
| L10 | 279.6 | 269.5 | 0.964 | 272.3 | 275.6 | 1.012 |

### 5.3 Intraday Seasonality (Test, UTC Buckets)

| UTC Bucket | Vol RMS Real | Vol RMS Gen | Spread Real | Spread Gen | Depth Real (lots) | Depth Gen (lots) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 07:30-09:30 | 0.3462 | 0.6624 | 1.0204 | 1.1491 | 5367.4 | 4663.9 |
| 09:30-11:30 | 0.2955 | 0.6843 | 1.0160 | 1.1993 | 5992.1 | 4810.4 |
| 11:30-13:30 | 0.3233 | 0.6525 | 1.0186 | 1.2274 | 6144.0 | 5149.3 |
| 13:30-15:00 | 0.3958 | 0.6151 | 1.0135 | 1.2126 | 7106.4 | 5610.9 |

### 5.4 VSTOXX Cross-Market Link (64 s Blocks)

| Period | Valid Starts | Spearman(VSTOXX, 64s RV) Real | Spearman(VSTOXX, 64s RV) Gen | Spearman(VSTOXX, Spread) Real | Spearman(VSTOXX, Spread) Gen |
| --- | ---: | ---: | ---: | ---: | ---: |
| Test (June) | 1900 | +0.195 | +0.405 | +0.151 | +0.218 |
| Stress (April) | 1904 | +0.664 | +0.862 | +0.389 | +0.407 |
