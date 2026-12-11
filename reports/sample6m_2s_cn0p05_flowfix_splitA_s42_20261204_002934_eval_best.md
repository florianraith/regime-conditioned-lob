# LOB GAN Evaluation — Split A (2s)

- **Config**: `sample6m_2s_cn0p05_flowfix`
- **Run**: `sample6m_2s_cn0p05_flowfix_splitA_s42_20261204_002934` (`best.pt`, step `24,000`, val score `0.0893`, seed `42`)
- **Parameters**: 2,331,310 (history GRU 67,200, G 1,339,949, D 924,161)
- **Simulation speed**: 0.71 ms / 64 s block (~0.30 s / full session batched)

## 1. Baselines vs LOB GAN — Validation & Test One-Step Realism

| Model | Val Score | Val `dm` KS | Val `spread` KS | Test `dm` KS | Test `spread` KS | Test `dv_a1` KS | `P(dm=0)` Gen (Real) | `dv` Adj Corr | Rollout Proj % | Rollout Invalid % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Persistence | 0.7483 | 0.0621 | **0.0006** | 0.0614 | **0.0007** | 0.4592 | 1.000 (0.877) | +0.002 (-0.301) | 0.01% | 0.2% |
| Gaussian VAR(1) | 0.4081 | 0.0500 | 0.0130 | 0.0562 | 0.0158 | 0.1838 | 0.787 (0.877) | -0.278 (-0.301) | 1.19% | 0.8% |
| k-NN (k=50) | 0.1201 | 0.0103 | 0.0081 | 0.0108 | 0.0048 | 0.1928 | 0.885 (0.877) | +0.252 (-0.301) | **0.00%** | **0.0%** |
| LOB GAN (sample6m_2s_cn0p05_flowfix, step 24,000) | **0.0893** | **0.0024** | 0.0088 | **0.0071** | 0.0092 | **0.0778** | **0.870** (0.877) | **-0.296** (-0.301) | 1.88% | 51.5% |

## 2. Baselines vs LOB GAN — Test 64 s Block Realism & Forecasting (June)

| Model | Price KS | Price W1 | Price KL | Price JS | Vol KS | Vol W1 | Vol KL | Vol JS | 64s Ret KS | `|r|` ACF MAE | CRPS 2s / 10s / 60s | Cov80 2s / 10s / 60s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Persistence | 0.1781 | 0.4523 | 5.1898 | 0.1501 | **0.0422** | **3.59** | 0.5239 | 0.0529 | 0.3700 | 0.0445 | 0.105 / 0.425 / 0.902 | **0.885** / 0.605 / 0.370 |
| Gaussian VAR(1) | 0.0917 | 0.2974 | 0.1130 | 0.0257 | 0.0673 | 11.03 | 0.0859 | 0.0165 | 0.1445 | 0.0441 | 0.100 / 0.351 / 0.781 | 0.975 / 0.960 / 0.985 |
| k-NN (k=50) | **0.0247** | **0.0645** | **0.0115** | **0.0030** | 0.0815 | 12.30 | 0.1738 | 0.0314 | **0.0483** | 0.0229 | 0.096 / 0.342 / **0.691** | 0.915 / **0.890** / 0.910 |
| LOB GAN (sample6m_2s_cn0p05_flowfix, step 24,000) | 0.0341 | 0.0779 | 0.0189 | 0.0053 | 0.0437 | 6.14 | **0.0409** | **0.0100** | 0.0653 | **0.0116** | **0.095** / **0.337** / 0.715 | 0.935 / 0.905 / **0.870** |

_LOB GAN 95% bootstrap CIs (over test contexts): Price KS = 0.0341 [0.0280, 0.0526], Volume KS = 0.0437 [0.0432, 0.0519]._

## 3. Long-Horizon Stability — Test (June)

| Horizon | Final-64s Price KS | Final-64s Vol KS | Horizon Ret KS | Horizon Ret Std (Gen / Real) | Depth Drift (End/Start) | Spread Drift (End/Start) | Proj % | Blow-up / Collapse |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64s | 0.0341 | 0.0437 | 0.0653 | 1.54 / 1.47 | 0.989 | 1.012 | 1.88% | 0 / 0 (of 4000) |
| 5min | 0.0474 | 0.1364 | 0.0687 | 4.00 / 3.31 | 0.955 | 1.022 | 1.90% | 0 / 0 (of 800) |
| 30min | 0.1139 | 0.4091 | 0.2013 | 32.24 / 6.54 | 0.767 | 1.038 | 2.03% | 0 / 0 (of 800) |
| 1h | 0.1319 | 0.4700 | 0.3925 | 63.03 / 10.38 | 0.743 | 1.051 | 2.12% | 0 / 0 (of 800) |

## 4. April Stress Test (2025-03-31 to 2025-04-17) vs Test (June)

| Period | 1-Step `dm` KS | 1-Step `sp` KS | `P(dm=0)` Gen (Real) | 64s Price KS | 64s Vol KS | 64s CRPS 60s (Cov80) | 30m Final Price KS | 30m Depth Drift | 30m Spread Drift | Real 64s RV Med (Train Pct) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Test (June) | 0.0071 | 0.0092 | 0.870 (0.877) | 0.0341 | 0.0437 | 0.715 (0.870) | 0.1139 | 0.767 | 1.038 | 1.73 (48.6%) |
| Stress (April) | 0.0273 | 0.0077 | 0.619 (0.609) | 0.0639 | 0.1224 | 2.092 (0.830) | 0.0478 | 1.475 | 0.994 | 3.39 (93.5%) |

## 5. Extra Realism Checks

_Stylized facts computed on `1h` long rollouts (June test, April stress on `30min` rollouts); VSTOXX correlations computed on 64 s block rollouts._

### 5.1 Signature Plot (Realised Variance per Second)

| Interval | Test Real RV/s | Test Gen RV/s | Test Ratio (Gen/Real) | April Real RV/s | April Gen RV/s | April Ratio (Gen/Real) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2s | 0.05350 | 0.25422 | 4.752 | 0.43831 | 0.23096 | 0.527 |
| 4s | 0.04771 | 0.24487 | 5.132 | 0.45340 | 0.21940 | 0.484 |
| 10s | 0.04072 | 0.25265 | 6.204 | 0.48578 | 0.21569 | 0.444 |
| 30s | 0.03522 | 0.30063 | 8.535 | 0.52248 | 0.22510 | 0.431 |
| 60s | 0.03217 | 0.35407 | 11.006 | 0.55296 | 0.23067 | 0.417 |
| 120s | 0.03075 | 0.43601 | 14.180 | 0.61113 | 0.24329 | 0.398 |
| 300s | 0.02859 | 0.59430 | 20.786 | 0.59664 | 0.26050 | 0.437 |

_Test intervals inside the 0.80–1.25 ratio band: 0/7._

### 5.2 Average Book Shape & Level-1 Queue (Test)

- **Level-1 queue**: KS = `0.2754`, W1 = `61.26` lots; L1 queue p10/p50/p90 real = 51/176/312, gen = 20/100/245 lots
- **April Level-1 queue**: KS = `0.2147`, W1 = `33.94` lots

| Level | Bid Real (lots) | Bid Gen (lots) | Bid Gen/Real | Ask Real (lots) | Ask Gen (lots) | Ask Gen/Real |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| L1 | 181.6 | 115.6 | 0.637 | 179.4 | 122.9 | 0.685 |
| L2 | 365.8 | 246.9 | 0.675 | 365.2 | 249.9 | 0.684 |
| L3 | 374.6 | 260.3 | 0.695 | 373.4 | 258.3 | 0.692 |
| L4 | 349.8 | 257.7 | 0.737 | 352.0 | 248.9 | 0.707 |
| L5 | 333.1 | 267.4 | 0.803 | 332.1 | 255.4 | 0.769 |
| L6 | 318.8 | 277.0 | 0.869 | 314.6 | 257.4 | 0.818 |
| L7 | 301.2 | 271.3 | 0.901 | 302.0 | 258.5 | 0.856 |
| L8 | 282.8 | 261.9 | 0.926 | 281.7 | 247.3 | 0.878 |
| L9 | 278.6 | 253.4 | 0.910 | 278.2 | 237.4 | 0.853 |
| L10 | 279.1 | 251.9 | 0.903 | 272.4 | 236.9 | 0.870 |

### 5.3 Intraday Seasonality (Test, UTC Buckets)

| UTC Bucket | Vol RMS Real | Vol RMS Gen | Spread Real | Spread Gen | Depth Real (lots) | Depth Gen (lots) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 07:30-09:30 | 0.3389 | 0.6110 | 1.0205 | 1.0639 | 5302.4 | 4379.6 |
| 09:30-11:30 | 0.2914 | 0.6668 | 1.0176 | 1.0745 | 6004.9 | 4674.1 |
| 11:30-13:30 | 0.3080 | 0.7570 | 1.0170 | 1.0912 | 6237.4 | 5009.6 |
| 13:30-15:00 | 0.3951 | 0.8175 | 1.0134 | 1.0940 | 7052.6 | 5357.5 |

### 5.4 VSTOXX Cross-Market Link (64 s Blocks)

| Period | Valid Starts | Spearman(VSTOXX, 64s RV) Real | Spearman(VSTOXX, 64s RV) Gen | Spearman(VSTOXX, Spread) Real | Spearman(VSTOXX, Spread) Gen |
| --- | ---: | ---: | ---: | ---: | ---: |
| Test (June) | 470 | +0.139 | +0.325 | +0.226 | +0.154 |
| Stress (April) | 477 | +0.668 | +0.748 | +0.400 | +0.631 |
