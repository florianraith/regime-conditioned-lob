# LOB GAN Evaluation — Split A (2s)

- **Config**: `sample6m_2s_markov`
- **Run**: `sample6m_2s_markov_splitA_s43_20261130_202250` (`best.pt`, step `8,000`, val score `0.2853`, seed `43`)
- **Parameters**: 2,165,806 (history GRU 0, G 1,307,181, D 858,625)
- **Simulation speed**: 0.24 ms / 64 s block (~0.10 s / full session batched)

## 1. Baselines vs LOB GAN — Validation & Test One-Step Realism

| Model | Val Score | Val `dm` KS | Val `spread` KS | Test `dm` KS | Test `spread` KS | Test `dv_a1` KS | `P(dm=0)` Gen (Real) | `dv` Adj Corr | Rollout Proj % | Rollout Invalid % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Persistence | 0.7483 | 0.0621 | **0.0006** | 0.0614 | **0.0007** | 0.4592 | 1.000 (0.877) | +0.002 (-0.301) | 0.01% | 0.2% |
| Gaussian VAR(1) | 0.4081 | 0.0500 | 0.0130 | 0.0562 | 0.0158 | 0.1838 | 0.787 (0.877) | -0.278 (-0.301) | 1.19% | 0.8% |
| k-NN (k=50) | **0.1201** | 0.0103 | 0.0081 | 0.0108 | 0.0048 | 0.1928 | **0.885** (0.877) | +0.252 (-0.301) | **0.00%** | **0.0%** |
| LOB GAN (sample6m_2s_markov, step 8,000) | 0.2853 | **0.0085** | 0.0164 | **0.0098** | 0.0141 | **0.0734** | 0.868 (0.877) | **-0.299** (-0.301) | 2.07% | 46.9% |

## 2. Baselines vs LOB GAN — Test 64 s Block Realism & Forecasting (June)

| Model | Price KS | Price W1 | Price KL | Price JS | Vol KS | Vol W1 | Vol KL | Vol JS | 64s Ret KS | `|r|` ACF MAE | CRPS 2s / 10s / 60s | Cov80 2s / 10s / 60s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Persistence | 0.1781 | 0.4523 | 5.1898 | 0.1501 | **0.0422** | **3.59** | 0.5239 | 0.0529 | 0.3700 | 0.0445 | 0.105 / 0.425 / 0.902 | **0.885** / 0.605 / 0.370 |
| Gaussian VAR(1) | 0.0917 | 0.2974 | 0.1130 | 0.0257 | 0.0673 | 11.03 | **0.0859** | **0.0165** | 0.1445 | 0.0441 | 0.100 / 0.351 / 0.781 | 0.975 / 0.960 / 0.985 |
| k-NN (k=50) | **0.0247** | **0.0645** | **0.0115** | **0.0030** | 0.0815 | 12.30 | 0.1738 | 0.0314 | **0.0483** | 0.0229 | 0.096 / 0.342 / **0.691** | 0.915 / **0.890** / **0.910** |
| LOB GAN (sample6m_2s_markov, step 8,000) | 0.0597 | 0.1583 | 0.0448 | 0.0125 | 0.1138 | 19.12 | 0.0897 | 0.0237 | 0.1110 | **0.0136** | **0.094** / **0.328** / 0.727 | 0.930 / 0.920 / 0.955 |

_LOB GAN 95% bootstrap CIs (over test contexts): Price KS = 0.0597 [0.0530, 0.0724], Volume KS = 0.1138 [0.1129, 0.1214]._

## 3. Long-Horizon Stability — Test (June)

| Horizon | Final-64s Price KS | Final-64s Vol KS | Horizon Ret KS | Horizon Ret Std (Gen / Real) | Depth Drift (End/Start) | Spread Drift (End/Start) | Proj % | Blow-up / Collapse |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64s | 0.0597 | 0.1138 | 0.1110 | 2.03 / 1.47 | 0.925 | 1.022 | 2.07% | 0 / 0 (of 4000) |
| 5min | 0.2187 | 0.6503 | 0.3812 | 6.78 / 3.31 | 0.596 | 1.074 | 6.13% | 0 / 587 (of 800) |
| 30min | 0.2972 | 0.8079 | 0.7438 | 39.61 / 6.54 | 1.339 | 1.230 | 16.11% | 0 / 700 (of 800) |
| 1h | 0.2821 | 0.8320 | 0.7888 | 75.48 / 10.38 | 1.349 | 1.238 | 18.06% | 0 / 725 (of 800) |

## 4. April Stress Test (2025-03-31 to 2025-04-17) vs Test (June)

| Period | 1-Step `dm` KS | 1-Step `sp` KS | `P(dm=0)` Gen (Real) | 64s Price KS | 64s Vol KS | 64s CRPS 60s (Cov80) | 30m Final Price KS | 30m Depth Drift | 30m Spread Drift | Real 64s RV Med (Train Pct) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Test (June) | 0.0098 | 0.0141 | 0.868 (0.877) | 0.0597 | 0.1138 | 0.727 (0.955) | 0.2972 | 1.339 | 1.230 | 1.73 (48.6%) |
| Stress (April) | 0.0464 | 0.0025 | 0.667 (0.609) | 0.0352 | 0.1050 | 2.163 (0.830) | 0.2066 | 2.175 | 1.177 | 3.39 (93.5%) |

## 5. Extra Realism Checks

_Stylized facts computed on `1h` long rollouts (June test, April stress on `30min` rollouts); VSTOXX correlations computed on 64 s block rollouts._

### 5.1 Signature Plot (Realised Variance per Second)

| Interval | Test Real RV/s | Test Gen RV/s | Test Ratio (Gen/Real) | April Real RV/s | April Gen RV/s | April Ratio (Gen/Real) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2s | 0.05350 | 0.10997 | 2.055 | 0.43831 | 0.14278 | 0.326 |
| 4s | 0.04771 | 0.11220 | 2.352 | 0.45340 | 0.14437 | 0.318 |
| 10s | 0.04072 | 0.11865 | 2.914 | 0.48578 | 0.15207 | 0.313 |
| 30s | 0.03522 | 0.14265 | 4.050 | 0.52248 | 0.17718 | 0.339 |
| 60s | 0.03217 | 0.18129 | 5.636 | 0.55296 | 0.21725 | 0.393 |
| 120s | 0.03075 | 0.25853 | 8.408 | 0.61113 | 0.29869 | 0.489 |
| 300s | 0.02859 | 0.49019 | 17.145 | 0.59664 | 0.53949 | 0.904 |

_Test intervals inside the 0.80–1.25 ratio band: 0/7._

### 5.2 Average Book Shape & Level-1 Queue (Test)

- **Level-1 queue**: KS = `0.7376`, W1 = `144.11` lots; L1 queue p10/p50/p90 real = 51/176/312, gen = 1/1/128 lots
- **April Level-1 queue**: KS = `0.6650`, W1 = `66.34` lots

| Level | Bid Real (lots) | Bid Gen (lots) | Bid Gen/Real | Ask Real (lots) | Ask Gen (lots) | Ask Gen/Real |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| L1 | 181.6 | 71.0 | 0.391 | 179.4 | 16.7 | 0.093 |
| L2 | 365.8 | 413.1 | 1.129 | 365.2 | 102.9 | 0.282 |
| L3 | 374.6 | 166.8 | 0.445 | 373.4 | 748.8 | 2.005 |
| L4 | 349.8 | 580.3 | 1.659 | 352.0 | 445.1 | 1.264 |
| L5 | 333.1 | 396.7 | 1.191 | 332.1 | 15.1 | 0.046 |
| L6 | 318.8 | 707.9 | 2.221 | 314.6 | 586.0 | 1.862 |
| L7 | 301.2 | 11.7 | 0.039 | 302.0 | 166.9 | 0.553 |
| L8 | 282.8 | 526.0 | 1.860 | 281.7 | 8.5 | 0.030 |
| L9 | 278.6 | 730.3 | 2.621 | 278.2 | 589.2 | 2.118 |
| L10 | 279.1 | 130.5 | 0.468 | 272.4 | 766.5 | 2.814 |

### 5.3 Intraday Seasonality (Test, UTC Buckets)

| UTC Bucket | Vol RMS Real | Vol RMS Gen | Spread Real | Spread Gen | Depth Real (lots) | Depth Gen (lots) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 07:30-09:30 | 0.3389 | 0.4760 | 1.0205 | 1.2581 | 5302.4 | 6974.0 |
| 09:30-11:30 | 0.2914 | 0.4660 | 1.0176 | 1.2775 | 6004.9 | 7156.7 |
| 11:30-13:30 | 0.3080 | 0.4677 | 1.0170 | 1.2828 | 6237.4 | 7217.6 |
| 13:30-15:00 | 0.3951 | 0.4681 | 1.0134 | 1.3008 | 7052.6 | 7395.8 |

### 5.4 VSTOXX Cross-Market Link (64 s Blocks)

| Period | Valid Starts | Spearman(VSTOXX, 64s RV) Real | Spearman(VSTOXX, 64s RV) Gen | Spearman(VSTOXX, Spread) Real | Spearman(VSTOXX, Spread) Gen |
| --- | ---: | ---: | ---: | ---: | ---: |
| Test (June) | 470 | +0.139 | +0.259 | +0.226 | +0.058 |
| Stress (April) | 477 | +0.668 | +0.701 | +0.400 | +0.433 |
