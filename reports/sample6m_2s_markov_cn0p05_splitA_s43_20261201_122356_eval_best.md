# LOB GAN Evaluation — Split A (2s)

- **Config**: `sample6m_2s_markov_cn0p05`
- **Run**: `sample6m_2s_markov_cn0p05_splitA_s43_20261201_122356` (`best.pt`, step `8,000`, val score `0.1979`, seed `43`)
- **Parameters**: 2,165,806 (history GRU 0, G 1,307,181, D 858,625)
- **Simulation speed**: 0.24 ms / 64 s block (~0.10 s / full session batched)

## 1. Baselines vs LOB GAN — Validation & Test One-Step Realism

| Model | Val Score | Val `dm` KS | Val `spread` KS | Test `dm` KS | Test `spread` KS | Test `dv_a1` KS | `P(dm=0)` Gen (Real) | `dv` Adj Corr | Rollout Proj % | Rollout Invalid % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Persistence | 0.7483 | 0.0621 | **0.0006** | 0.0614 | **0.0007** | 0.4592 | 1.000 (0.877) | +0.002 (-0.301) | 0.01% | 0.2% |
| Gaussian VAR(1) | 0.4081 | 0.0500 | 0.0130 | 0.0562 | 0.0158 | 0.1838 | 0.787 (0.877) | -0.278 (-0.301) | 1.19% | 0.8% |
| k-NN (k=50) | **0.1201** | **0.0103** | 0.0081 | 0.0108 | 0.0048 | 0.1928 | **0.885** (0.877) | +0.252 (-0.301) | **0.00%** | **0.0%** |
| LOB GAN (sample6m_2s_markov_cn0p05, step 8,000) | 0.1979 | 0.0127 | 0.0175 | **0.0099** | 0.0144 | **0.0789** | 0.866 (0.877) | **-0.282** (-0.301) | 2.24% | 51.5% |

## 2. Baselines vs LOB GAN — Test 64 s Block Realism & Forecasting (June)

| Model | Price KS | Price W1 | Price KL | Price JS | Vol KS | Vol W1 | Vol KL | Vol JS | 64s Ret KS | `|r|` ACF MAE | CRPS 2s / 10s / 60s | Cov80 2s / 10s / 60s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Persistence | 0.1781 | 0.4523 | 5.1898 | 0.1501 | **0.0422** | **3.59** | 0.5239 | 0.0529 | 0.3700 | 0.0445 | 0.105 / 0.425 / 0.902 | **0.885** / 0.605 / 0.370 |
| Gaussian VAR(1) | 0.0917 | 0.2974 | 0.1130 | 0.0257 | 0.0673 | 11.03 | 0.0859 | 0.0165 | 0.1445 | 0.0441 | 0.100 / 0.351 / 0.781 | 0.975 / 0.960 / 0.985 |
| k-NN (k=50) | **0.0247** | **0.0645** | **0.0115** | **0.0030** | 0.0815 | 12.30 | 0.1738 | 0.0314 | **0.0483** | 0.0229 | 0.096 / 0.342 / **0.691** | 0.915 / **0.890** / 0.910 |
| LOB GAN (sample6m_2s_markov_cn0p05, step 8,000) | 0.0366 | 0.0776 | 0.0179 | 0.0050 | 0.0492 | 7.71 | **0.0494** | **0.0112** | 0.0700 | **0.0129** | **0.094** / **0.328** / 0.708 | 0.930 / 0.930 / **0.895** |

_LOB GAN 95% bootstrap CIs (over test contexts): Price KS = 0.0366 [0.0263, 0.0499], Volume KS = 0.0492 [0.0490, 0.0593]._

## 3. Long-Horizon Stability — Test (June)

| Horizon | Final-64s Price KS | Final-64s Vol KS | Horizon Ret KS | Horizon Ret Std (Gen / Real) | Depth Drift (End/Start) | Spread Drift (End/Start) | Proj % | Blow-up / Collapse |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64s | 0.0366 | 0.0492 | 0.0700 | 1.61 / 1.47 | 0.991 | 1.007 | 2.24% | 0 / 0 (of 4000) |
| 5min | 0.0628 | 0.1065 | 0.0675 | 3.73 / 3.31 | 0.968 | 1.006 | 2.26% | 0 / 0 (of 800) |
| 30min | 0.0662 | 0.2496 | 0.1300 | 9.26 / 6.54 | 0.902 | 1.014 | 2.32% | 0 / 4 (of 800) |
| 1h | 0.0543 | 0.2901 | 0.1112 | 13.98 / 10.38 | 0.913 | 1.019 | 2.42% | 0 / 17 (of 800) |

## 4. April Stress Test (2025-03-31 to 2025-04-17) vs Test (June)

| Period | 1-Step `dm` KS | 1-Step `sp` KS | `P(dm=0)` Gen (Real) | 64s Price KS | 64s Vol KS | 64s CRPS 60s (Cov80) | 30m Final Price KS | 30m Depth Drift | 30m Spread Drift | Real 64s RV Med (Train Pct) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Test (June) | 0.0099 | 0.0144 | 0.866 (0.877) | 0.0366 | 0.0492 | 0.708 (0.895) | 0.0662 | 0.902 | 1.014 | 1.73 (48.6%) |
| Stress (April) | 0.0345 | 0.0059 | 0.671 (0.609) | 0.0536 | 0.0877 | 2.114 (0.785) | 0.0868 | 1.377 | 1.013 | 3.39 (93.5%) |

## 5. Extra Realism Checks

_Stylized facts computed on `1h` long rollouts (June test, April stress on `30min` rollouts); VSTOXX correlations computed on 64 s block rollouts._

### 5.1 Signature Plot (Realised Variance per Second)

| Interval | Test Real RV/s | Test Gen RV/s | Test Ratio (Gen/Real) | April Real RV/s | April Gen RV/s | April Ratio (Gen/Real) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2s | 0.05350 | 0.06652 | 1.243 | 0.43831 | 0.13485 | 0.308 |
| 4s | 0.04771 | 0.06073 | 1.273 | 0.45340 | 0.12914 | 0.285 |
| 10s | 0.04072 | 0.05346 | 1.313 | 0.48578 | 0.12061 | 0.248 |
| 30s | 0.03522 | 0.04714 | 1.338 | 0.52248 | 0.11365 | 0.218 |
| 60s | 0.03217 | 0.04558 | 1.417 | 0.55296 | 0.11170 | 0.202 |
| 120s | 0.03075 | 0.04448 | 1.447 | 0.61113 | 0.11069 | 0.181 |
| 300s | 0.02859 | 0.04599 | 1.609 | 0.59664 | 0.11241 | 0.188 |

_Test intervals inside the 0.80–1.25 ratio band: 1/7._

### 5.2 Average Book Shape & Level-1 Queue (Test)

- **Level-1 queue**: KS = `0.1370`, W1 = `29.24` lots; L1 queue p10/p50/p90 real = 51/176/312, gen = 31/137/289 lots
- **April Level-1 queue**: KS = `0.1134`, W1 = `27.36` lots

| Level | Bid Real (lots) | Bid Gen (lots) | Bid Gen/Real | Ask Real (lots) | Ask Gen (lots) | Ask Gen/Real |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| L1 | 181.6 | 146.8 | 0.808 | 179.4 | 156.1 | 0.870 |
| L2 | 365.8 | 309.8 | 0.847 | 365.2 | 325.0 | 0.890 |
| L3 | 374.6 | 335.1 | 0.894 | 373.4 | 357.3 | 0.957 |
| L4 | 349.8 | 315.8 | 0.903 | 352.0 | 326.8 | 0.928 |
| L5 | 333.1 | 294.5 | 0.884 | 332.1 | 315.6 | 0.950 |
| L6 | 318.8 | 275.1 | 0.863 | 314.6 | 290.2 | 0.922 |
| L7 | 301.2 | 268.5 | 0.892 | 302.0 | 268.5 | 0.889 |
| L8 | 282.8 | 249.0 | 0.880 | 281.7 | 240.1 | 0.852 |
| L9 | 278.6 | 248.0 | 0.890 | 278.2 | 228.0 | 0.820 |
| L10 | 279.1 | 253.7 | 0.909 | 272.4 | 228.6 | 0.839 |

### 5.3 Intraday Seasonality (Test, UTC Buckets)

| UTC Bucket | Vol RMS Real | Vol RMS Gen | Spread Real | Spread Gen | Depth Real (lots) | Depth Gen (lots) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 07:30-09:30 | 0.3389 | 0.3887 | 1.0205 | 1.0521 | 5302.4 | 5384.8 |
| 09:30-11:30 | 0.2914 | 0.3473 | 1.0176 | 1.0562 | 6004.9 | 5612.6 |
| 11:30-13:30 | 0.3080 | 0.3492 | 1.0170 | 1.0631 | 6237.4 | 5314.4 |
| 13:30-15:00 | 0.3951 | 0.3899 | 1.0134 | 1.0680 | 7052.6 | 5372.5 |

### 5.4 VSTOXX Cross-Market Link (64 s Blocks)

| Period | Valid Starts | Spearman(VSTOXX, 64s RV) Real | Spearman(VSTOXX, 64s RV) Gen | Spearman(VSTOXX, Spread) Real | Spearman(VSTOXX, Spread) Gen |
| --- | ---: | ---: | ---: | ---: | ---: |
| Test (June) | 470 | +0.139 | +0.270 | +0.226 | +0.204 |
| Stress (April) | 477 | +0.668 | +0.660 | +0.400 | +0.641 |
