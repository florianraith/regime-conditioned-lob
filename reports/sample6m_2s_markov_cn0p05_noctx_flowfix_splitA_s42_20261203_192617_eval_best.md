# LOB GAN Evaluation — Split A (2s)

- **Config**: `sample6m_2s_markov_cn0p05_noctx_flowfix`
- **Run**: `sample6m_2s_markov_cn0p05_noctx_flowfix_splitA_s42_20261203_192617` (`best.pt`, step `76,000`, val score `0.1305`, seed `42`)
- **Parameters**: 2,159,662 (history GRU 0, G 1,305,133, D 854,529)
- **Simulation speed**: 0.23 ms / 64 s block (~0.10 s / full session batched)

## 1. Baselines vs LOB GAN — Validation & Test One-Step Realism

| Model | Val Score | Val `dm` KS | Val `spread` KS | Test `dm` KS | Test `spread` KS | Test `dv_a1` KS | `P(dm=0)` Gen (Real) | `dv` Adj Corr | Rollout Proj % | Rollout Invalid % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Persistence | 0.7483 | 0.0621 | **0.0006** | 0.0614 | **0.0007** | 0.4592 | 1.000 (0.877) | +0.002 (-0.301) | 0.01% | 0.2% |
| Gaussian VAR(1) | 0.4081 | 0.0500 | 0.0130 | 0.0562 | 0.0158 | 0.1838 | 0.787 (0.877) | -0.278 (-0.301) | 1.19% | 0.8% |
| k-NN (k=50) | **0.1201** | **0.0103** | 0.0081 | **0.0108** | 0.0048 | 0.1928 | **0.885** (0.877) | +0.252 (-0.301) | **0.00%** | **0.0%** |
| LOB GAN (sample6m_2s_markov_cn0p05_noctx_flowfix, step 76,000) | 0.1305 | 0.0128 | 0.0094 | 0.0157 | 0.0083 | **0.0637** | 0.855 (0.877) | **-0.290** (-0.301) | 0.48% | 13.8% |

## 2. Baselines vs LOB GAN — Test 64 s Block Realism & Forecasting (June)

| Model | Price KS | Price W1 | Price KL | Price JS | Vol KS | Vol W1 | Vol KL | Vol JS | 64s Ret KS | `|r|` ACF MAE | CRPS 2s / 10s / 60s | Cov80 2s / 10s / 60s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Persistence | 0.1781 | 0.4523 | 5.1898 | 0.1501 | 0.0422 | **3.59** | 0.5239 | 0.0529 | 0.3700 | 0.0445 | 0.105 / 0.425 / 0.902 | **0.885** / 0.605 / 0.370 |
| Gaussian VAR(1) | 0.0917 | 0.2974 | 0.1130 | 0.0257 | 0.0673 | 11.03 | 0.0859 | 0.0165 | 0.1445 | 0.0441 | 0.100 / 0.351 / 0.781 | 0.975 / 0.960 / 0.985 |
| k-NN (k=50) | **0.0247** | **0.0645** | **0.0115** | **0.0030** | 0.0815 | 12.30 | 0.1738 | 0.0314 | **0.0483** | 0.0229 | 0.096 / 0.342 / **0.691** | 0.915 / **0.890** / **0.910** |
| LOB GAN (sample6m_2s_markov_cn0p05_noctx_flowfix, step 76,000) | 0.0470 | 0.1152 | 0.0221 | 0.0062 | **0.0414** | 6.50 | **0.0401** | **0.0099** | 0.0753 | **0.0175** | **0.095** / **0.336** / 0.727 | 0.945 / 0.925 / 0.930 |

_LOB GAN 95% bootstrap CIs (over test contexts): Price KS = 0.0470 [0.0362, 0.0603], Volume KS = 0.0414 [0.0430, 0.0493]._

## 3. Long-Horizon Stability — Test (June)

| Horizon | Final-64s Price KS | Final-64s Vol KS | Horizon Ret KS | Horizon Ret Std (Gen / Real) | Depth Drift (End/Start) | Spread Drift (End/Start) | Proj % | Blow-up / Collapse |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64s | 0.0470 | 0.0414 | 0.0753 | 1.87 / 1.47 | 0.997 | 1.003 | 0.48% | 0 / 0 (of 4000) |
| 5min | 0.0613 | 0.1165 | 0.0887 | 4.22 / 3.31 | 1.004 | 1.002 | 0.48% | 0 / 0 (of 800) |
| 30min | 0.0654 | 0.1957 | 0.1338 | 10.61 / 6.54 | 1.122 | 1.000 | 0.48% | 0 / 0 (of 800) |
| 1h | 0.0443 | 0.2475 | 0.1237 | 15.74 / 10.38 | 1.222 | 0.995 | 0.48% | 0 / 0 (of 800) |

## 4. April Stress Test (2025-03-31 to 2025-04-17) vs Test (June)

| Period | 1-Step `dm` KS | 1-Step `sp` KS | `P(dm=0)` Gen (Real) | 64s Price KS | 64s Vol KS | 64s CRPS 60s (Cov80) | 30m Final Price KS | 30m Depth Drift | 30m Spread Drift | Real 64s RV Med (Train Pct) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Test (June) | 0.0157 | 0.0083 | 0.855 (0.877) | 0.0470 | 0.0414 | 0.727 (0.930) | 0.0654 | 1.122 | 1.000 | 1.73 (48.6%) |
| Stress (April) | 0.0388 | 0.0423 | 0.534 (0.609) | 0.0581 | 0.1157 | 2.202 (0.835) | 0.1110 | 1.591 | 0.887 | 3.39 (93.5%) |

## 5. Extra Realism Checks

_Stylized facts computed on `1h` long rollouts (June test, April stress on `30min` rollouts); VSTOXX correlations computed on 64 s block rollouts._

### 5.1 Signature Plot (Realised Variance per Second)

| Interval | Test Real RV/s | Test Gen RV/s | Test Ratio (Gen/Real) | April Real RV/s | April Gen RV/s | April Ratio (Gen/Real) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2s | 0.05350 | 0.09033 | 1.688 | 0.43831 | 0.15035 | 0.343 |
| 4s | 0.04771 | 0.08167 | 1.712 | 0.45340 | 0.14179 | 0.313 |
| 10s | 0.04072 | 0.07331 | 1.800 | 0.48578 | 0.13521 | 0.278 |
| 30s | 0.03522 | 0.06680 | 1.896 | 0.52248 | 0.13100 | 0.251 |
| 60s | 0.03217 | 0.06517 | 2.026 | 0.55296 | 0.12918 | 0.234 |
| 120s | 0.03075 | 0.06362 | 2.069 | 0.61113 | 0.12732 | 0.208 |
| 300s | 0.02859 | 0.06346 | 2.219 | 0.59664 | 0.12775 | 0.214 |

_Test intervals inside the 0.80–1.25 ratio band: 0/7._

### 5.2 Average Book Shape & Level-1 Queue (Test)

- **Level-1 queue**: KS = `0.1100`, W1 = `20.56` lots; L1 queue p10/p50/p90 real = 51/176/312, gen = 37/144/306 lots
- **April Level-1 queue**: KS = `0.2076`, W1 = `38.55` lots

| Level | Bid Real (lots) | Bid Gen (lots) | Bid Gen/Real | Ask Real (lots) | Ask Gen (lots) | Ask Gen/Real |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| L1 | 181.6 | 156.7 | 0.863 | 179.4 | 163.6 | 0.912 |
| L2 | 365.8 | 344.1 | 0.940 | 365.2 | 349.3 | 0.956 |
| L3 | 374.6 | 374.4 | 0.999 | 373.4 | 368.3 | 0.986 |
| L4 | 349.8 | 364.9 | 1.043 | 352.0 | 361.0 | 1.026 |
| L5 | 333.1 | 361.1 | 1.084 | 332.1 | 358.5 | 1.079 |
| L6 | 318.8 | 349.7 | 1.097 | 314.6 | 348.2 | 1.107 |
| L7 | 301.2 | 339.3 | 1.127 | 302.0 | 338.3 | 1.120 |
| L8 | 282.8 | 332.3 | 1.175 | 281.7 | 332.3 | 1.180 |
| L9 | 278.6 | 335.1 | 1.202 | 278.2 | 338.5 | 1.217 |
| L10 | 279.1 | 344.8 | 1.236 | 272.4 | 345.4 | 1.268 |

### 5.3 Intraday Seasonality (Test, UTC Buckets)

| UTC Bucket | Vol RMS Real | Vol RMS Gen | Spread Real | Spread Gen | Depth Real (lots) | Depth Gen (lots) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 07:30-09:30 | 0.3389 | 0.4408 | 1.0205 | 1.0385 | 5302.4 | 6037.1 |
| 09:30-11:30 | 0.2914 | 0.4223 | 1.0176 | 1.0314 | 6004.9 | 6567.0 |
| 11:30-13:30 | 0.3080 | 0.4227 | 1.0170 | 1.0318 | 6237.4 | 6668.8 |
| 13:30-15:00 | 0.3951 | 0.4151 | 1.0134 | 1.0280 | 7052.6 | 7227.6 |

### 5.4 VSTOXX Cross-Market Link (64 s Blocks)

| Period | Valid Starts | Spearman(VSTOXX, 64s RV) Real | Spearman(VSTOXX, 64s RV) Gen | Spearman(VSTOXX, Spread) Real | Spearman(VSTOXX, Spread) Gen |
| --- | ---: | ---: | ---: | ---: | ---: |
| Test (June) | 470 | +0.139 | +0.113 | +0.226 | +0.263 |
| Stress (April) | 477 | +0.668 | +0.827 | +0.400 | +0.845 |
