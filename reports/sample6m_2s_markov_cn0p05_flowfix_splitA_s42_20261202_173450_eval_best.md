# LOB GAN Evaluation — Split A (2s)

- **Config**: `sample6m_2s_markov_cn0p05_flowfix`
- **Run**: `sample6m_2s_markov_cn0p05_flowfix_splitA_s42_20261202_173450` (`best.pt`, step `20,000`, val score `0.1194`, seed `42`)
- **Parameters**: 2,165,806 (history GRU 0, G 1,307,181, D 858,625)
- **Simulation speed**: 0.24 ms / 64 s block (~0.10 s / full session batched)

## 1. Baselines vs LOB GAN — Validation & Test One-Step Realism

| Model | Val Score | Val `dm` KS | Val `spread` KS | Test `dm` KS | Test `spread` KS | Test `dv_a1` KS | `P(dm=0)` Gen (Real) | `dv` Adj Corr | Rollout Proj % | Rollout Invalid % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Persistence | 0.7483 | 0.0621 | **0.0006** | 0.0614 | **0.0007** | 0.4592 | 1.000 (0.877) | +0.002 (-0.301) | 0.01% | 0.2% |
| Gaussian VAR(1) | 0.4081 | 0.0500 | 0.0130 | 0.0562 | 0.0158 | 0.1838 | 0.787 (0.877) | -0.278 (-0.301) | 1.19% | 0.8% |
| k-NN (k=50) | 0.1201 | 0.0103 | 0.0081 | **0.0108** | 0.0048 | 0.1928 | **0.885** (0.877) | +0.252 (-0.301) | **0.00%** | **0.0%** |
| LOB GAN (sample6m_2s_markov_cn0p05_flowfix, step 20,000) | **0.1194** | **0.0081** | 0.0101 | 0.0113 | 0.0102 | **0.0728** | **0.869** (0.877) | **-0.297** (-0.301) | 2.03% | 55.4% |

## 2. Baselines vs LOB GAN — Test 64 s Block Realism & Forecasting (June)

| Model | Price KS | Price W1 | Price KL | Price JS | Vol KS | Vol W1 | Vol KL | Vol JS | 64s Ret KS | `|r|` ACF MAE | CRPS 2s / 10s / 60s | Cov80 2s / 10s / 60s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Persistence | 0.1781 | 0.4523 | 5.1898 | 0.1501 | **0.0422** | **3.59** | 0.5239 | 0.0529 | 0.3700 | 0.0445 | 0.105 / 0.425 / 0.902 | **0.885** / 0.605 / 0.370 |
| Gaussian VAR(1) | 0.0917 | 0.2974 | 0.1130 | 0.0257 | 0.0673 | 11.03 | 0.0859 | 0.0165 | 0.1445 | 0.0441 | 0.100 / 0.351 / 0.781 | 0.975 / 0.960 / 0.985 |
| k-NN (k=50) | **0.0247** | **0.0645** | **0.0115** | **0.0030** | 0.0815 | 12.30 | 0.1738 | 0.0314 | **0.0483** | 0.0229 | 0.096 / 0.342 / **0.691** | 0.915 / **0.890** / 0.910 |
| LOB GAN (sample6m_2s_markov_cn0p05_flowfix, step 20,000) | 0.0258 | 0.0685 | 0.0126 | 0.0034 | 0.0553 | 7.17 | **0.0440** | **0.0108** | 0.0495 | **0.0115** | **0.094** / **0.334** / 0.706 | 0.930 / **0.890** / **0.885** |

_LOB GAN 95% bootstrap CIs (over test contexts): Price KS = 0.0258 [0.0209, 0.0477], Volume KS = 0.0553 [0.0533, 0.0642]._

## 3. Long-Horizon Stability — Test (June)

| Horizon | Final-64s Price KS | Final-64s Vol KS | Horizon Ret KS | Horizon Ret Std (Gen / Real) | Depth Drift (End/Start) | Spread Drift (End/Start) | Proj % | Blow-up / Collapse |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64s | 0.0258 | 0.0553 | 0.0495 | 1.54 / 1.47 | 1.010 | 1.000 | 2.03% | 0 / 0 (of 4000) |
| 5min | 0.0399 | 0.1383 | 0.0475 | 4.74 / 3.31 | 1.055 | 0.997 | 2.07% | 0 / 2 (of 800) |
| 30min | 0.0365 | 0.4772 | 0.0812 | 10.45 / 6.54 | 1.373 | 0.990 | 2.15% | 0 / 0 (of 800) |
| 1h | 0.0286 | 0.5974 | 0.0463 | 14.71 / 10.38 | 1.590 | 0.990 | 2.10% | 0 / 0 (of 800) |

## 4. April Stress Test (2025-03-31 to 2025-04-17) vs Test (June)

| Period | 1-Step `dm` KS | 1-Step `sp` KS | `P(dm=0)` Gen (Real) | 64s Price KS | 64s Vol KS | 64s CRPS 60s (Cov80) | 30m Final Price KS | 30m Depth Drift | 30m Spread Drift | Real 64s RV Med (Train Pct) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Test (June) | 0.0113 | 0.0102 | 0.869 (0.877) | 0.0258 | 0.0553 | 0.706 (0.885) | 0.0365 | 1.373 | 0.990 | 1.73 (48.6%) |
| Stress (April) | 0.0088 | 0.0113 | 0.620 (0.609) | 0.0478 | 0.0965 | 2.150 (0.790) | 0.0610 | 2.108 | 0.955 | 3.39 (93.5%) |

## 5. Extra Realism Checks

_Stylized facts computed on `1h` long rollouts (June test, April stress on `30min` rollouts); VSTOXX correlations computed on 64 s block rollouts._

### 5.1 Signature Plot (Realised Variance per Second)

| Interval | Test Real RV/s | Test Gen RV/s | Test Ratio (Gen/Real) | April Real RV/s | April Gen RV/s | April Ratio (Gen/Real) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2s | 0.05350 | 0.06681 | 1.249 | 0.43831 | 0.34151 | 0.779 |
| 4s | 0.04771 | 0.06129 | 1.285 | 0.45340 | 0.33611 | 0.741 |
| 10s | 0.04072 | 0.05438 | 1.335 | 0.48578 | 0.33407 | 0.688 |
| 30s | 0.03522 | 0.04926 | 1.398 | 0.52248 | 0.33827 | 0.647 |
| 60s | 0.03217 | 0.04764 | 1.481 | 0.55296 | 0.35531 | 0.643 |
| 120s | 0.03075 | 0.04848 | 1.577 | 0.61113 | 0.39802 | 0.651 |
| 300s | 0.02859 | 0.05188 | 1.814 | 0.59664 | 0.46457 | 0.779 |

_Test intervals inside the 0.80–1.25 ratio band: 1/7._

### 5.2 Average Book Shape & Level-1 Queue (Test)

- **Level-1 queue**: KS = `0.1913`, W1 = `54.09` lots; L1 queue p10/p50/p90 real = 51/176/312, gen = 57/215/442 lots
- **April Level-1 queue**: KS = `0.2082`, W1 = `59.44` lots

| Level | Bid Real (lots) | Bid Gen (lots) | Bid Gen/Real | Ask Real (lots) | Ask Gen (lots) | Ask Gen/Real |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| L1 | 181.6 | 223.0 | 1.228 | 179.4 | 246.0 | 1.371 |
| L2 | 365.8 | 456.1 | 1.247 | 365.2 | 460.3 | 1.260 |
| L3 | 374.6 | 499.6 | 1.334 | 373.4 | 465.5 | 1.247 |
| L4 | 349.8 | 490.6 | 1.402 | 352.0 | 465.2 | 1.322 |
| L5 | 333.1 | 468.1 | 1.405 | 332.1 | 447.0 | 1.346 |
| L6 | 318.8 | 430.4 | 1.350 | 314.6 | 416.2 | 1.323 |
| L7 | 301.2 | 409.2 | 1.359 | 302.0 | 401.1 | 1.328 |
| L8 | 282.8 | 399.3 | 1.412 | 281.7 | 377.2 | 1.339 |
| L9 | 278.6 | 396.6 | 1.423 | 278.2 | 372.7 | 1.339 |
| L10 | 279.1 | 396.5 | 1.421 | 272.4 | 379.2 | 1.392 |

### 5.3 Intraday Seasonality (Test, UTC Buckets)

| UTC Bucket | Vol RMS Real | Vol RMS Gen | Spread Real | Spread Gen | Depth Real (lots) | Depth Gen (lots) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 07:30-09:30 | 0.3389 | 0.4776 | 1.0205 | 1.0388 | 5302.4 | 7267.1 |
| 09:30-11:30 | 0.2914 | 0.3145 | 1.0176 | 1.0217 | 6004.9 | 8309.9 |
| 11:30-13:30 | 0.3080 | 0.3126 | 1.0170 | 1.0265 | 6237.4 | 8265.7 |
| 13:30-15:00 | 0.3951 | 0.3791 | 1.0134 | 1.0313 | 7052.6 | 8981.8 |

### 5.4 VSTOXX Cross-Market Link (64 s Blocks)

| Period | Valid Starts | Spearman(VSTOXX, 64s RV) Real | Spearman(VSTOXX, 64s RV) Gen | Spearman(VSTOXX, Spread) Real | Spearman(VSTOXX, Spread) Gen |
| --- | ---: | ---: | ---: | ---: | ---: |
| Test (June) | 470 | +0.139 | +0.284 | +0.226 | +0.337 |
| Stress (April) | 477 | +0.668 | +0.693 | +0.400 | +0.722 |
