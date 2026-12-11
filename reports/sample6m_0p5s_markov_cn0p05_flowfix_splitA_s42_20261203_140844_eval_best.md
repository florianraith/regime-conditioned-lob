# LOB GAN Evaluation — Split A (0p5s)

- **Config**: `sample6m_0p5s_markov_cn0p05_flowfix`
- **Run**: `sample6m_0p5s_markov_cn0p05_flowfix_splitA_s42_20261203_140844` (`best.pt`, step `50,000`, val score `0.1342`, seed `42`)
- **Parameters**: 2,165,806 (history GRU 0, G 1,307,181, D 858,625)
- **Simulation speed**: 1.16 ms / 64 s block (~0.49 s / full session batched)

## 1. Baselines vs LOB GAN — Validation & Test One-Step Realism

| Model | Val Score | Val `dm` KS | Val `spread` KS | Test `dm` KS | Test `spread` KS | Test `dv_a1` KS | `P(dm=0)` Gen (Real) | `dv` Adj Corr | Rollout Proj % | Rollout Invalid % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Persistence | 0.6133 | 0.0223 | 0.0015 | 0.0229 | **0.0004** | 0.2982 | 1.000 (0.955) | +0.001 (-0.304) | **0.00%** | **0.0%** |
| Gaussian VAR(1) | 0.2745 | 0.0073 | 0.0082 | 0.0075 | 0.0086 | 0.2890 | 0.967 (0.955) | **-0.275** (-0.304) | 0.67% | 0.9% |
| k-NN (k=50) | 0.2283 | **0.0048** | **0.0002** | **0.0049** | 0.0013 | 0.3181 | 0.963 (0.955) | +0.248 (-0.304) | **0.00%** | **0.0%** |
| LOB GAN (sample6m_0p5s_markov_cn0p05_flowfix, step 50,000) | **0.1342** | 0.0054 | 0.0058 | 0.0066 | 0.0051 | **0.2106** | **0.949** (0.955) | -0.269 (-0.304) | 0.41% | 13.9% |

## 2. Baselines vs LOB GAN — Test 64 s Block Realism & Forecasting (June)

| Model | Price KS | Price W1 | Price KL | Price JS | Vol KS | Vol W1 | Vol KL | Vol JS | 64s Ret KS | `|r|` ACF MAE | CRPS 2s / 10s / 60s | Cov80 2s / 10s / 60s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Persistence | 0.1264 | 0.3297 | 3.7237 | 0.1081 | **0.0451** | **3.68** | 0.5844 | 0.0585 | 0.3580 | 0.0456 | 0.115 / 0.292 / 1.067 | **0.875** / **0.740** / 0.315 |
| Gaussian VAR(1) | **0.0238** | 0.0672 | 0.0414 | 0.0060 | 0.1665 | 27.58 | 0.1393 | 0.0311 | **0.0450** | 0.0448 | 0.110 / 0.262 / 0.824 | 0.880 / 0.960 / 0.900 |
| k-NN (k=50) | 0.0397 | 0.1068 | 0.0168 | 0.0044 | 0.0857 | 13.12 | 0.1978 | 0.0340 | 0.1087 | 0.0265 | **0.107** / 0.257 / 0.876 | 0.890 / 0.910 / **0.850** |
| LOB GAN (sample6m_0p5s_markov_cn0p05_flowfix, step 50,000) | 0.0246 | **0.0612** | **0.0124** | **0.0031** | 0.0557 | 8.87 | **0.0554** | **0.0127** | 0.0683 | **0.0107** | 0.108 / **0.248** / **0.798** | 0.910 / 0.945 / 0.860 |

_LOB GAN 95% bootstrap CIs (over test contexts): Price KS = 0.0246 [0.0196, 0.0420], Volume KS = 0.0557 [0.0557, 0.0657]._

## 3. Long-Horizon Stability — Test (June)

| Horizon | Final-64s Price KS | Final-64s Vol KS | Horizon Ret KS | Horizon Ret Std (Gen / Real) | Depth Drift (End/Start) | Spread Drift (End/Start) | Proj % | Blow-up / Collapse |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64s | 0.0246 | 0.0557 | 0.0683 | 1.52 / 1.59 | 1.003 | 1.001 | 0.41% | 0 / 0 (of 4000) |
| 5min | 0.0203 | 0.0974 | 0.1162 | 3.46 / 3.02 | 1.020 | 0.998 | 0.41% | 0 / 0 (of 800) |
| 30min | 0.0251 | 0.1976 | 0.1750 | 11.34 / 6.56 | 1.168 | 0.997 | 0.41% | 0 / 0 (of 800) |
| 1h | 0.0355 | 0.1365 | 0.1738 | 45.71 / 10.39 | 1.183 | 1.001 | 0.45% | 3 / 3 (of 800) |

## 4. April Stress Test (2025-03-31 to 2025-04-17) vs Test (June)

| Period | 1-Step `dm` KS | 1-Step `sp` KS | `P(dm=0)` Gen (Real) | 64s Price KS | 64s Vol KS | 64s CRPS 60s (Cov80) | 30m Final Price KS | 30m Depth Drift | 30m Spread Drift | Real 64s RV Med (Train Pct) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Test (June) | 0.0066 | 0.0051 | 0.949 (0.955) | 0.0246 | 0.0557 | 0.798 (0.860) | 0.0251 | 1.168 | 0.997 | 2.00 (49.1%) |
| Stress (April) | 0.0093 | 0.0032 | 0.799 (0.800) | 0.0469 | 0.1016 | 2.522 (0.785) | 0.1418 | 0.869 | 1.057 | 3.87 (92.8%) |

## 5. Extra Realism Checks

_Stylized facts computed on `1h` long rollouts (June test, April stress on `30min` rollouts); VSTOXX correlations computed on 64 s block rollouts._

### 5.1 Signature Plot (Realised Variance per Second)

| Interval | Test Real RV/s | Test Gen RV/s | Test Ratio (Gen/Real) | April Real RV/s | April Gen RV/s | April Ratio (Gen/Real) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2s | 0.05426 | 0.06874 | 1.267 | 0.43878 | 1.06681 | 2.431 |
| 4s | 0.04853 | 0.06225 | 1.283 | 0.44452 | 1.05758 | 2.379 |
| 10s | 0.04132 | 0.05498 | 1.331 | 0.47469 | 1.05648 | 2.226 |
| 30s | 0.03520 | 0.05255 | 1.493 | 0.57002 | 1.10953 | 1.946 |
| 60s | 0.03286 | 0.05533 | 1.684 | 0.58001 | 1.20771 | 2.082 |
| 120s | 0.03158 | 0.06527 | 2.067 | 0.61594 | 1.39467 | 2.264 |
| 300s | 0.03004 | 0.09393 | 3.126 | 0.58034 | 1.89915 | 3.272 |

_Test intervals inside the 0.80–1.25 ratio band: 0/7._

### 5.2 Average Book Shape & Level-1 Queue (Test)

- **Level-1 queue**: KS = `0.0625`, W1 = `14.20` lots; L1 queue p10/p50/p90 real = 51/177/313, gen = 49/181/349 lots
- **April Level-1 queue**: KS = `0.1909`, W1 = `18.51` lots

| Level | Bid Real (lots) | Bid Gen (lots) | Bid Gen/Real | Ask Real (lots) | Ask Gen (lots) | Ask Gen/Real |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| L1 | 181.8 | 187.0 | 1.028 | 180.1 | 199.9 | 1.110 |
| L2 | 366.1 | 383.9 | 1.049 | 365.7 | 396.6 | 1.085 |
| L3 | 375.0 | 409.6 | 1.092 | 373.6 | 397.8 | 1.065 |
| L4 | 350.1 | 385.3 | 1.100 | 352.3 | 385.4 | 1.094 |
| L5 | 333.4 | 371.9 | 1.116 | 332.4 | 363.6 | 1.094 |
| L6 | 319.1 | 354.3 | 1.110 | 314.7 | 351.0 | 1.115 |
| L7 | 301.5 | 341.7 | 1.133 | 302.0 | 331.6 | 1.098 |
| L8 | 283.2 | 328.0 | 1.158 | 281.9 | 311.7 | 1.106 |
| L9 | 279.0 | 326.5 | 1.170 | 278.5 | 305.1 | 1.096 |
| L10 | 279.5 | 327.3 | 1.171 | 272.7 | 301.1 | 1.104 |

### 5.3 Intraday Seasonality (Test, UTC Buckets)

| UTC Bucket | Vol RMS Real | Vol RMS Gen | Spread Real | Spread Gen | Depth Real (lots) | Depth Gen (lots) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 07:30-09:30 | 0.1882 | 0.2742 | 1.0216 | 1.0373 | 5305.1 | 6971.7 |
| 09:30-11:30 | 0.1615 | 0.1643 | 1.0181 | 1.0248 | 6003.9 | 6576.5 |
| 11:30-13:30 | 0.1724 | 0.1729 | 1.0177 | 1.0276 | 6238.3 | 6709.6 |
| 13:30-15:00 | 0.2266 | 0.2154 | 1.0132 | 1.0350 | 7051.2 | 6910.3 |

### 5.4 VSTOXX Cross-Market Link (64 s Blocks)

| Period | Valid Starts | Spearman(VSTOXX, 64s RV) Real | Spearman(VSTOXX, 64s RV) Gen | Spearman(VSTOXX, Spread) Real | Spearman(VSTOXX, Spread) Gen |
| --- | ---: | ---: | ---: | ---: | ---: |
| Test (June) | 469 | +0.149 | +0.261 | +0.125 | +0.315 |
| Stress (April) | 478 | +0.666 | +0.781 | +0.492 | +0.817 |
