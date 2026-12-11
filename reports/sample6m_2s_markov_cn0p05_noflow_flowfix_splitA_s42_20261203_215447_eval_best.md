# LOB GAN Evaluation — Split A (2s)

- **Config**: `sample6m_2s_markov_cn0p05_noflow_flowfix`
- **Run**: `sample6m_2s_markov_cn0p05_noflow_flowfix_splitA_s42_20261203_215447` (`best.pt`, step `72,000`, val score `0.0901`, seed `42`)
- **Parameters**: 2,161,966 (history GRU 0, G 1,305,901, D 856,065)
- **Simulation speed**: 0.24 ms / 64 s block (~0.10 s / full session batched)

## 1. Baselines vs LOB GAN — Validation & Test One-Step Realism

| Model | Val Score | Val `dm` KS | Val `spread` KS | Test `dm` KS | Test `spread` KS | Test `dv_a1` KS | `P(dm=0)` Gen (Real) | `dv` Adj Corr | Rollout Proj % | Rollout Invalid % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Persistence | 0.7483 | 0.0621 | **0.0006** | 0.0614 | **0.0007** | 0.4592 | 1.000 (0.877) | +0.002 (-0.301) | 0.01% | 0.2% |
| Gaussian VAR(1) | 0.4081 | 0.0500 | 0.0130 | 0.0562 | 0.0158 | 0.1838 | 0.787 (0.877) | -0.278 (-0.301) | 1.19% | 0.8% |
| k-NN (k=50) | 0.1201 | 0.0103 | 0.0081 | **0.0108** | 0.0048 | 0.1928 | **0.885** (0.877) | +0.252 (-0.301) | **0.00%** | **0.0%** |
| LOB GAN (sample6m_2s_markov_cn0p05_noflow_flowfix, step 72,000) | **0.0901** | **0.0077** | 0.0097 | 0.0115 | 0.0116 | **0.0775** | 0.867 (0.877) | **-0.292** (-0.301) | 0.71% | 22.4% |

## 2. Baselines vs LOB GAN — Test 64 s Block Realism & Forecasting (June)

| Model | Price KS | Price W1 | Price KL | Price JS | Vol KS | Vol W1 | Vol KL | Vol JS | 64s Ret KS | `|r|` ACF MAE | CRPS 2s / 10s / 60s | Cov80 2s / 10s / 60s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Persistence | 0.1781 | 0.4523 | 5.1898 | 0.1501 | 0.0422 | **3.59** | 0.5239 | 0.0529 | 0.3700 | 0.0445 | 0.105 / 0.425 / 0.902 | **0.885** / 0.605 / 0.370 |
| Gaussian VAR(1) | 0.0917 | 0.2974 | 0.1130 | 0.0257 | 0.0673 | 11.03 | 0.0859 | 0.0165 | 0.1445 | 0.0441 | 0.100 / 0.351 / 0.781 | 0.975 / 0.960 / 0.985 |
| k-NN (k=50) | **0.0247** | 0.0645 | **0.0115** | **0.0030** | 0.0815 | 12.30 | 0.1738 | 0.0314 | 0.0483 | 0.0229 | 0.096 / 0.342 / **0.691** | 0.915 / **0.890** / 0.910 |
| LOB GAN (sample6m_2s_markov_cn0p05_noflow_flowfix, step 72,000) | 0.0248 | **0.0574** | 0.0140 | 0.0039 | **0.0364** | 5.88 | **0.0402** | **0.0097** | **0.0353** | **0.0101** | **0.094** / **0.330** / 0.706 | 0.940 / 0.900 / **0.900** |

_LOB GAN 95% bootstrap CIs (over test contexts): Price KS = 0.0248 [0.0214, 0.0388], Volume KS = 0.0364 [0.0375, 0.0436]._

## 3. Long-Horizon Stability — Test (June)

| Horizon | Final-64s Price KS | Final-64s Vol KS | Horizon Ret KS | Horizon Ret Std (Gen / Real) | Depth Drift (End/Start) | Spread Drift (End/Start) | Proj % | Blow-up / Collapse |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64s | 0.0248 | 0.0364 | 0.0353 | 1.57 / 1.47 | 0.998 | 1.003 | 0.71% | 0 / 0 (of 4000) |
| 5min | 0.0498 | 0.0735 | 0.0725 | 3.84 / 3.31 | 0.993 | 1.003 | 0.71% | 0 / 0 (of 800) |
| 30min | 0.0297 | 0.1055 | 0.0938 | 8.54 / 6.54 | 1.023 | 1.000 | 0.70% | 0 / 0 (of 800) |
| 1h | 0.0399 | 0.1045 | 0.0700 | 13.86 / 10.38 | 1.037 | 0.998 | 0.71% | 0 / 0 (of 800) |

## 4. April Stress Test (2025-03-31 to 2025-04-17) vs Test (June)

| Period | 1-Step `dm` KS | 1-Step `sp` KS | `P(dm=0)` Gen (Real) | 64s Price KS | 64s Vol KS | 64s CRPS 60s (Cov80) | 30m Final Price KS | 30m Depth Drift | 30m Spread Drift | Real 64s RV Med (Train Pct) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Test (June) | 0.0115 | 0.0116 | 0.867 (0.877) | 0.0248 | 0.0364 | 0.706 (0.900) | 0.0297 | 1.023 | 1.000 | 1.73 (48.6%) |
| Stress (April) | 0.0312 | 0.0020 | 0.628 (0.609) | 0.0355 | 0.1076 | 2.256 (0.815) | 0.1406 | 0.852 | 1.015 | 3.39 (93.5%) |

## 5. Extra Realism Checks

_Stylized facts computed on `1h` long rollouts (June test, April stress on `30min` rollouts); VSTOXX correlations computed on 64 s block rollouts._

### 5.1 Signature Plot (Realised Variance per Second)

| Interval | Test Real RV/s | Test Gen RV/s | Test Ratio (Gen/Real) | April Real RV/s | April Gen RV/s | April Ratio (Gen/Real) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2s | 0.05350 | 0.06822 | 1.275 | 0.43831 | 0.78271 | 1.786 |
| 4s | 0.04771 | 0.06250 | 1.310 | 0.45340 | 0.78232 | 1.725 |
| 10s | 0.04072 | 0.05492 | 1.349 | 0.48578 | 0.79301 | 1.632 |
| 30s | 0.03522 | 0.04901 | 1.391 | 0.52248 | 0.85006 | 1.627 |
| 60s | 0.03217 | 0.04724 | 1.469 | 0.55296 | 0.92300 | 1.669 |
| 120s | 0.03075 | 0.04729 | 1.538 | 0.61113 | 1.10448 | 1.807 |
| 300s | 0.02859 | 0.04808 | 1.682 | 0.59664 | 1.61485 | 2.707 |

_Test intervals inside the 0.80–1.25 ratio band: 0/7._

### 5.2 Average Book Shape & Level-1 Queue (Test)

- **Level-1 queue**: KS = `0.0481`, W1 = `8.37` lots; L1 queue p10/p50/p90 real = 51/176/312, gen = 42/166/318 lots
- **April Level-1 queue**: KS = `0.1678`, W1 = `18.13` lots

| Level | Bid Real (lots) | Bid Gen (lots) | Bid Gen/Real | Ask Real (lots) | Ask Gen (lots) | Ask Gen/Real |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| L1 | 181.6 | 166.4 | 0.916 | 179.4 | 181.4 | 1.011 |
| L2 | 365.8 | 351.0 | 0.959 | 365.2 | 354.8 | 0.972 |
| L3 | 374.6 | 371.6 | 0.992 | 373.4 | 365.1 | 0.978 |
| L4 | 349.8 | 349.0 | 0.998 | 352.0 | 346.0 | 0.983 |
| L5 | 333.1 | 334.4 | 1.004 | 332.1 | 331.6 | 0.999 |
| L6 | 318.8 | 321.3 | 1.008 | 314.6 | 316.5 | 1.006 |
| L7 | 301.2 | 305.6 | 1.015 | 302.0 | 299.7 | 0.992 |
| L8 | 282.8 | 288.1 | 1.019 | 281.7 | 279.7 | 0.993 |
| L9 | 278.6 | 281.9 | 1.012 | 278.2 | 273.1 | 0.982 |
| L10 | 279.1 | 284.6 | 1.020 | 272.4 | 272.2 | 0.999 |

### 5.3 Intraday Seasonality (Test, UTC Buckets)

| UTC Bucket | Vol RMS Real | Vol RMS Gen | Spread Real | Spread Gen | Depth Real (lots) | Depth Gen (lots) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 07:30-09:30 | 0.3389 | 0.4227 | 1.0205 | 1.0341 | 5302.4 | 5604.8 |
| 09:30-11:30 | 0.2914 | 0.3021 | 1.0176 | 1.0287 | 6004.9 | 6034.8 |
| 11:30-13:30 | 0.3080 | 0.3551 | 1.0170 | 1.0432 | 6237.4 | 6191.0 |
| 13:30-15:00 | 0.3951 | 0.4277 | 1.0134 | 1.0467 | 7052.6 | 6490.9 |

### 5.4 VSTOXX Cross-Market Link (64 s Blocks)

| Period | Valid Starts | Spearman(VSTOXX, 64s RV) Real | Spearman(VSTOXX, 64s RV) Gen | Spearman(VSTOXX, Spread) Real | Spearman(VSTOXX, Spread) Gen |
| --- | ---: | ---: | ---: | ---: | ---: |
| Test (June) | 470 | +0.139 | +0.281 | +0.226 | +0.285 |
| Stress (April) | 477 | +0.668 | +0.767 | +0.400 | +0.652 |
