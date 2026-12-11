# LOB GAN Evaluation — Split A (2s)

- **Config**: `sample6m_2s_markov_cn0p05`
- **Run**: `sample6m_2s_markov_cn0p05_splitA_s42_20261130_175120` (`best.pt`, step `98,000`, val score `0.1502`, seed `42`)
- **Parameters**: 2,165,806 (history GRU 0, G 1,307,181, D 858,625)
- **Simulation speed**: 0.24 ms / 64 s block (~0.10 s / full session batched)

## 1. Baselines vs LOB GAN — Validation & Test One-Step Realism

| Model | Val Score | Val `dm` KS | Val `spread` KS | Test `dm` KS | Test `spread` KS | Test `dv_a1` KS | `P(dm=0)` Gen (Real) | `dv` Adj Corr | Rollout Proj % | Rollout Invalid % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Persistence | 0.7483 | 0.0621 | **0.0006** | 0.0614 | **0.0007** | 0.4592 | 1.000 (0.877) | +0.002 (-0.301) | 0.01% | 0.2% |
| Gaussian VAR(1) | 0.4081 | 0.0500 | 0.0130 | 0.0562 | 0.0158 | 0.1838 | 0.787 (0.877) | -0.278 (-0.301) | 1.19% | 0.8% |
| k-NN (k=50) | **0.1201** | 0.0103 | 0.0081 | **0.0108** | 0.0048 | 0.1928 | **0.885** (0.877) | +0.252 (-0.301) | **0.00%** | **0.0%** |
| LOB GAN (sample6m_2s_markov_cn0p05, step 98,000) | 0.1502 | **0.0050** | 0.0091 | 0.0109 | 0.0099 | **0.0741** | **0.869** (0.877) | **-0.291** (-0.301) | 0.56% | 17.5% |

## 2. Baselines vs LOB GAN — Test 64 s Block Realism & Forecasting (June)

| Model | Price KS | Price W1 | Price KL | Price JS | Vol KS | Vol W1 | Vol KL | Vol JS | 64s Ret KS | `|r|` ACF MAE | CRPS 2s / 10s / 60s | Cov80 2s / 10s / 60s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Persistence | 0.1781 | 0.4523 | 5.1898 | 0.1501 | 0.0422 | **3.59** | 0.5239 | 0.0529 | 0.3700 | 0.0445 | 0.105 / 0.425 / 0.902 | **0.885** / 0.605 / 0.370 |
| Gaussian VAR(1) | 0.0917 | 0.2974 | 0.1130 | 0.0257 | 0.0673 | 11.03 | 0.0859 | 0.0165 | 0.1445 | 0.0441 | 0.100 / 0.351 / 0.781 | 0.975 / 0.960 / 0.985 |
| k-NN (k=50) | **0.0247** | 0.0645 | **0.0115** | **0.0030** | 0.0815 | 12.30 | 0.1738 | 0.0314 | 0.0483 | 0.0229 | 0.096 / 0.342 / **0.691** | 0.915 / **0.890** / 0.910 |
| LOB GAN (sample6m_2s_markov_cn0p05, step 98,000) | 0.0253 | **0.0618** | 0.0130 | 0.0036 | **0.0336** | 5.29 | **0.0395** | **0.0095** | **0.0438** | **0.0094** | **0.094** / **0.324** / 0.719 | 0.935 / 0.910 / **0.890** |

_LOB GAN 95% bootstrap CIs (over test contexts): Price KS = 0.0253 [0.0236, 0.0407], Volume KS = 0.0336 [0.0343, 0.0409]._

## 3. Long-Horizon Stability — Test (June)

| Horizon | Final-64s Price KS | Final-64s Vol KS | Horizon Ret KS | Horizon Ret Std (Gen / Real) | Depth Drift (End/Start) | Spread Drift (End/Start) | Proj % | Blow-up / Collapse |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64s | 0.0253 | 0.0336 | 0.0438 | 1.55 / 1.47 | 0.998 | 1.004 | 0.56% | 0 / 0 (of 4000) |
| 5min | 0.0444 | 0.0594 | 0.0812 | 3.67 / 3.31 | 1.007 | 0.998 | 0.56% | 0 / 0 (of 800) |
| 30min | 0.0453 | 0.0591 | 0.0912 | 9.89 / 6.54 | 1.030 | 1.003 | 0.55% | 0 / 0 (of 800) |
| 1h | 0.0338 | 0.0676 | 0.0813 | 17.42 / 10.38 | 1.061 | 1.003 | 0.56% | 0 / 0 (of 800) |

## 4. April Stress Test (2025-03-31 to 2025-04-17) vs Test (June)

| Period | 1-Step `dm` KS | 1-Step `sp` KS | `P(dm=0)` Gen (Real) | 64s Price KS | 64s Vol KS | 64s CRPS 60s (Cov80) | 30m Final Price KS | 30m Depth Drift | 30m Spread Drift | Real 64s RV Med (Train Pct) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Test (June) | 0.0109 | 0.0099 | 0.869 (0.877) | 0.0253 | 0.0336 | 0.719 (0.890) | 0.0453 | 1.030 | 1.003 | 1.73 (48.6%) |
| Stress (April) | 0.0523 | 0.0140 | 0.668 (0.609) | 0.0652 | 0.0959 | 2.178 (0.795) | 0.0588 | 1.188 | 1.014 | 3.39 (93.5%) |

## 5. Extra Realism Checks

_Stylized facts computed on `1h` long rollouts (June test, April stress on `30min` rollouts); VSTOXX correlations computed on 64 s block rollouts._

### 5.1 Signature Plot (Realised Variance per Second)

| Interval | Test Real RV/s | Test Gen RV/s | Test Ratio (Gen/Real) | April Real RV/s | April Gen RV/s | April Ratio (Gen/Real) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2s | 0.05350 | 0.07408 | 1.385 | 0.43831 | 0.40611 | 0.927 |
| 4s | 0.04771 | 0.06771 | 1.419 | 0.45340 | 0.40711 | 0.898 |
| 10s | 0.04072 | 0.06129 | 1.505 | 0.48578 | 0.42148 | 0.868 |
| 30s | 0.03522 | 0.05648 | 1.603 | 0.52248 | 0.47165 | 0.903 |
| 60s | 0.03217 | 0.05418 | 1.684 | 0.55296 | 0.54953 | 0.994 |
| 120s | 0.03075 | 0.05506 | 1.791 | 0.61113 | 0.66540 | 1.089 |
| 300s | 0.02859 | 0.05853 | 2.047 | 0.59664 | 0.99132 | 1.662 |

_Test intervals inside the 0.80–1.25 ratio band: 0/7._

### 5.2 Average Book Shape & Level-1 Queue (Test)

- **Level-1 queue**: KS = `0.0585`, W1 = `14.11` lots; L1 queue p10/p50/p90 real = 51/176/312, gen = 40/163/336 lots
- **April Level-1 queue**: KS = `0.1555`, W1 = `14.58` lots

| Level | Bid Real (lots) | Bid Gen (lots) | Bid Gen/Real | Ask Real (lots) | Ask Gen (lots) | Ask Gen/Real |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| L1 | 181.6 | 170.4 | 0.939 | 179.4 | 184.2 | 1.027 |
| L2 | 365.8 | 355.2 | 0.971 | 365.2 | 357.4 | 0.979 |
| L3 | 374.6 | 371.2 | 0.991 | 373.4 | 365.1 | 0.978 |
| L4 | 349.8 | 349.3 | 0.998 | 352.0 | 343.8 | 0.977 |
| L5 | 333.1 | 335.8 | 1.008 | 332.1 | 330.6 | 0.995 |
| L6 | 318.8 | 321.6 | 1.009 | 314.6 | 315.2 | 1.002 |
| L7 | 301.2 | 308.7 | 1.025 | 302.0 | 303.2 | 1.004 |
| L8 | 282.8 | 292.7 | 1.035 | 281.7 | 285.8 | 1.015 |
| L9 | 278.6 | 283.9 | 1.019 | 278.2 | 277.3 | 0.997 |
| L10 | 279.1 | 287.1 | 1.029 | 272.4 | 281.8 | 1.035 |

### 5.3 Intraday Seasonality (Test, UTC Buckets)

| UTC Bucket | Vol RMS Real | Vol RMS Gen | Spread Real | Spread Gen | Depth Real (lots) | Depth Gen (lots) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 07:30-09:30 | 0.3389 | 0.5182 | 1.0205 | 1.0402 | 5302.4 | 5080.2 |
| 09:30-11:30 | 0.2914 | 0.3116 | 1.0176 | 1.0338 | 6004.9 | 5726.2 |
| 11:30-13:30 | 0.3080 | 0.3379 | 1.0170 | 1.0395 | 6237.4 | 6455.0 |
| 13:30-15:00 | 0.3951 | 0.3915 | 1.0134 | 1.0312 | 7052.6 | 7451.8 |

### 5.4 VSTOXX Cross-Market Link (64 s Blocks)

| Period | Valid Starts | Spearman(VSTOXX, 64s RV) Real | Spearman(VSTOXX, 64s RV) Gen | Spearman(VSTOXX, Spread) Real | Spearman(VSTOXX, Spread) Gen |
| --- | ---: | ---: | ---: | ---: | ---: |
| Test (June) | 470 | +0.139 | +0.220 | +0.226 | +0.324 |
| Stress (April) | 477 | +0.668 | +0.684 | +0.400 | +0.372 |
