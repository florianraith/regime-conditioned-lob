# LOB GAN Evaluation — Split A (2s)

- **Config**: `sample6m_2s_markov_cn0p05`
- **Run**: `sample6m_2s_markov_cn0p05_splitA_s44_20261201_145447` (`best.pt`, step `34,000`, val score `0.1605`, seed `44`)
- **Parameters**: 2,165,806 (history GRU 0, G 1,307,181, D 858,625)
- **Simulation speed**: 0.25 ms / 64 s block (~0.10 s / full session batched)

## 1. Baselines vs LOB GAN — Validation & Test One-Step Realism

| Model | Val Score | Val `dm` KS | Val `spread` KS | Test `dm` KS | Test `spread` KS | Test `dv_a1` KS | `P(dm=0)` Gen (Real) | `dv` Adj Corr | Rollout Proj % | Rollout Invalid % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Persistence | 0.7483 | 0.0621 | **0.0006** | 0.0614 | **0.0007** | 0.4592 | 1.000 (0.877) | +0.002 (-0.301) | 0.01% | 0.2% |
| Gaussian VAR(1) | 0.4081 | 0.0500 | 0.0130 | 0.0562 | 0.0158 | 0.1838 | 0.787 (0.877) | -0.278 (-0.301) | 1.19% | 0.8% |
| k-NN (k=50) | **0.1201** | 0.0103 | 0.0081 | **0.0108** | 0.0048 | 0.1928 | **0.885** (0.877) | +0.252 (-0.301) | **0.00%** | **0.0%** |
| LOB GAN (sample6m_2s_markov_cn0p05, step 34,000) | 0.1605 | **0.0094** | 0.0111 | 0.0113 | 0.0102 | **0.0701** | 0.867 (0.877) | **-0.294** (-0.301) | 0.81% | 25.1% |

## 2. Baselines vs LOB GAN — Test 64 s Block Realism & Forecasting (June)

| Model | Price KS | Price W1 | Price KL | Price JS | Vol KS | Vol W1 | Vol KL | Vol JS | 64s Ret KS | `|r|` ACF MAE | CRPS 2s / 10s / 60s | Cov80 2s / 10s / 60s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Persistence | 0.1781 | 0.4523 | 5.1898 | 0.1501 | 0.0422 | **3.59** | 0.5239 | 0.0529 | 0.3700 | 0.0445 | 0.105 / 0.425 / 0.902 | **0.885** / 0.605 / 0.370 |
| Gaussian VAR(1) | 0.0917 | 0.2974 | 0.1130 | 0.0257 | 0.0673 | 11.03 | 0.0859 | 0.0165 | 0.1445 | 0.0441 | 0.100 / 0.351 / 0.781 | 0.975 / 0.960 / 0.985 |
| k-NN (k=50) | **0.0247** | **0.0645** | **0.0115** | **0.0030** | 0.0815 | 12.30 | 0.1738 | 0.0314 | **0.0483** | 0.0229 | 0.096 / 0.342 / **0.691** | 0.915 / **0.890** / 0.910 |
| LOB GAN (sample6m_2s_markov_cn0p05, step 34,000) | 0.0284 | 0.0665 | 0.0141 | 0.0040 | **0.0360** | 5.58 | **0.0392** | **0.0094** | 0.0495 | **0.0118** | **0.092** / **0.332** / 0.708 | 0.945 / 0.915 / **0.885** |

_LOB GAN 95% bootstrap CIs (over test contexts): Price KS = 0.0284 [0.0219, 0.0453], Volume KS = 0.0360 [0.0374, 0.0467]._

## 3. Long-Horizon Stability — Test (June)

| Horizon | Final-64s Price KS | Final-64s Vol KS | Horizon Ret KS | Horizon Ret Std (Gen / Real) | Depth Drift (End/Start) | Spread Drift (End/Start) | Proj % | Blow-up / Collapse |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64s | 0.0284 | 0.0360 | 0.0495 | 1.57 / 1.47 | 0.997 | 1.002 | 0.81% | 0 / 0 (of 4000) |
| 5min | 0.0469 | 0.0594 | 0.0788 | 3.51 / 3.31 | 0.998 | 0.999 | 0.81% | 0 / 0 (of 800) |
| 30min | 0.0617 | 0.1609 | 0.1087 | 11.00 / 6.54 | 0.943 | 1.020 | 0.82% | 0 / 0 (of 800) |
| 1h | 0.0709 | 0.2144 | 0.1100 | 16.78 / 10.38 | 0.934 | 1.024 | 0.85% | 0 / 0 (of 800) |

## 4. April Stress Test (2025-03-31 to 2025-04-17) vs Test (June)

| Period | 1-Step `dm` KS | 1-Step `sp` KS | `P(dm=0)` Gen (Real) | 64s Price KS | 64s Vol KS | 64s CRPS 60s (Cov80) | 30m Final Price KS | 30m Depth Drift | 30m Spread Drift | Real 64s RV Med (Train Pct) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Test (June) | 0.0113 | 0.0102 | 0.867 (0.877) | 0.0284 | 0.0360 | 0.708 (0.885) | 0.0617 | 0.943 | 1.020 | 1.73 (48.6%) |
| Stress (April) | 0.0232 | 0.0068 | 0.628 (0.609) | 0.0500 | 0.0799 | 2.077 (0.805) | 0.0432 | 0.827 | 1.047 | 3.39 (93.5%) |

## 5. Extra Realism Checks

_Stylized facts computed on `1h` long rollouts (June test, April stress on `30min` rollouts); VSTOXX correlations computed on 64 s block rollouts._

### 5.1 Signature Plot (Realised Variance per Second)

| Interval | Test Real RV/s | Test Gen RV/s | Test Ratio (Gen/Real) | April Real RV/s | April Gen RV/s | April Ratio (Gen/Real) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2s | 0.05350 | 0.08539 | 1.596 | 0.43831 | 0.32137 | 0.733 |
| 4s | 0.04771 | 0.07734 | 1.621 | 0.45340 | 0.31862 | 0.703 |
| 10s | 0.04072 | 0.06869 | 1.687 | 0.48578 | 0.31661 | 0.652 |
| 30s | 0.03522 | 0.06216 | 1.765 | 0.52248 | 0.32060 | 0.614 |
| 60s | 0.03217 | 0.06078 | 1.889 | 0.55296 | 0.32499 | 0.588 |
| 120s | 0.03075 | 0.06111 | 1.988 | 0.61113 | 0.33281 | 0.545 |
| 300s | 0.02859 | 0.06352 | 2.222 | 0.59664 | 0.38030 | 0.637 |

_Test intervals inside the 0.80–1.25 ratio band: 0/7._

### 5.2 Average Book Shape & Level-1 Queue (Test)

- **Level-1 queue**: KS = `0.1207`, W1 = `22.81` lots; L1 queue p10/p50/p90 real = 51/176/312, gen = 34/140/313 lots
- **April Level-1 queue**: KS = `0.2212`, W1 = `15.80` lots

| Level | Bid Real (lots) | Bid Gen (lots) | Bid Gen/Real | Ask Real (lots) | Ask Gen (lots) | Ask Gen/Real |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| L1 | 181.6 | 153.1 | 0.843 | 179.4 | 165.7 | 0.924 |
| L2 | 365.8 | 319.0 | 0.872 | 365.2 | 325.5 | 0.891 |
| L3 | 374.6 | 342.0 | 0.913 | 373.4 | 341.3 | 0.914 |
| L4 | 349.8 | 325.5 | 0.930 | 352.0 | 324.5 | 0.922 |
| L5 | 333.1 | 312.5 | 0.938 | 332.1 | 315.2 | 0.949 |
| L6 | 318.8 | 302.7 | 0.950 | 314.6 | 304.7 | 0.969 |
| L7 | 301.2 | 282.9 | 0.939 | 302.0 | 288.0 | 0.954 |
| L8 | 282.8 | 267.5 | 0.946 | 281.7 | 274.5 | 0.974 |
| L9 | 278.6 | 260.0 | 0.933 | 278.2 | 268.6 | 0.966 |
| L10 | 279.1 | 263.0 | 0.942 | 272.4 | 262.9 | 0.965 |

### 5.3 Intraday Seasonality (Test, UTC Buckets)

| UTC Bucket | Vol RMS Real | Vol RMS Gen | Spread Real | Spread Gen | Depth Real (lots) | Depth Gen (lots) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 07:30-09:30 | 0.3389 | 0.4052 | 1.0205 | 1.0363 | 5302.4 | 5990.1 |
| 09:30-11:30 | 0.2914 | 0.3593 | 1.0176 | 1.0473 | 6004.9 | 5580.9 |
| 11:30-13:30 | 0.3080 | 0.4358 | 1.0170 | 1.0660 | 6237.4 | 5346.5 |
| 13:30-15:00 | 0.3951 | 0.4678 | 1.0134 | 1.0568 | 7052.6 | 6152.1 |

### 5.4 VSTOXX Cross-Market Link (64 s Blocks)

| Period | Valid Starts | Spearman(VSTOXX, 64s RV) Real | Spearman(VSTOXX, 64s RV) Gen | Spearman(VSTOXX, Spread) Real | Spearman(VSTOXX, Spread) Gen |
| --- | ---: | ---: | ---: | ---: | ---: |
| Test (June) | 470 | +0.139 | +0.297 | +0.226 | +0.290 |
| Stress (April) | 477 | +0.668 | +0.768 | +0.400 | +0.545 |
