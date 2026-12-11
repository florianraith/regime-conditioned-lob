# LOB GAN Evaluation — Split A (2s)

- **Run**: `splitA_2s_s42_markov_20261130_115311` (`best.pt`, step `8,000`, val score `0.2180`, seed `42`)
- **Parameters**: 2,165,806 (history GRU 0, G 1,307,181, D 858,625)
- **Simulation speed**: 0.24 ms / 64 s block (~0.10 s / full session batched)

## 1. Baselines vs LOB GAN — Validation & Test One-Step Realism

| Model | Val Score | Val `dm` KS | Val `spread` KS | Test `dm` KS | Test `spread` KS | Test `dv_a1` KS | `P(dm=0)` Gen (Real) | `dv` Adj Corr | Rollout Proj % | Rollout Invalid % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Persistence | 0.7483 | 0.0621 | **0.0006** | 0.0614 | **0.0007** | 0.4592 | 1.000 (0.877) | +0.002 (-0.301) | 0.01% | 0.2% |
| Gaussian VAR(1) | 0.4081 | 0.0500 | 0.0130 | 0.0562 | 0.0158 | 0.1838 | 0.787 (0.877) | -0.278 (-0.301) | 1.19% | 0.8% |
| k-NN (k=50) | **0.1201** | **0.0103** | 0.0081 | 0.0108 | 0.0048 | 0.1928 | **0.885** (0.877) | +0.252 (-0.301) | **0.00%** | **0.0%** |
| LOB GAN (step 8,000) | 0.2180 | 0.0112 | 0.0178 | **0.0087** | 0.0138 | **0.0838** | 0.868 (0.877) | **-0.280** (-0.301) | 1.85% | 44.7% |

## 2. Baselines vs LOB GAN — Test 64 s Block Realism & Forecasting (June)

| Model | Price KS | Price W1 | Price KL | Price JS | Vol KS | Vol W1 | Vol KL | Vol JS | 64s Ret KS | `|r|` ACF MAE | CRPS 2s / 10s / 60s | Cov80 2s / 10s / 60s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Persistence | 0.1781 | 0.4523 | 5.1898 | 0.1501 | **0.0422** | **3.59** | 0.5239 | 0.0529 | 0.3700 | 0.0445 | 0.105 / 0.425 / 0.902 | **0.885** / 0.605 / 0.370 |
| Gaussian VAR(1) | 0.0917 | 0.2974 | 0.1130 | 0.0257 | 0.0673 | 11.03 | 0.0859 | **0.0165** | 0.1445 | 0.0441 | 0.100 / 0.351 / 0.781 | 0.975 / 0.960 / 0.985 |
| k-NN (k=50) | **0.0247** | **0.0645** | **0.0115** | **0.0030** | 0.0815 | 12.30 | 0.1738 | 0.0314 | **0.0483** | 0.0229 | 0.096 / 0.342 / **0.691** | 0.915 / **0.890** / **0.910** |
| LOB GAN (step 8,000) | 0.0426 | 0.1055 | 0.0296 | 0.0084 | 0.1119 | 18.15 | **0.0805** | 0.0214 | 0.0653 | **0.0090** | **0.094** / **0.333** / 0.698 | 0.930 / 0.895 / 0.935 |

_LOB GAN 95% bootstrap CIs (over test contexts): Price KS = 0.0426 [0.0365, 0.0579], Volume KS = 0.1119 [0.1087, 0.1207]._

## 3. Long-Horizon Stability — Test (June)

| Horizon | Final-64s Price KS | Final-64s Vol KS | Horizon Ret KS | Horizon Ret Std (Gen / Real) | Depth Drift (End/Start) | Spread Drift (End/Start) | Proj % | Blow-up / Collapse |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64s | 0.0426 | 0.1119 | 0.0653 | 1.87 / 1.47 | 1.024 | 1.030 | 1.85% | 0 / 0 (of 4000) |
| 5min | 0.2356 | 0.6021 | 0.2688 | 6.36 / 3.31 | 1.535 | 1.315 | 2.27% | 0 / 0 (of 800) |
| 30min | 0.3719 | 0.8875 | 0.7587 | 18.42 / 6.54 | 1.190 | 6.145 | 9.76% | 68 / 38 (of 800) |
| 1h | 0.3332 | 0.8903 | 0.8250 | 26.09 / 10.38 | 1.284 | 12.308 | 12.04% | 646 / 40 (of 800) |

## 4. April Stress Test (2025-03-31 to 2025-04-17) vs Test (June)

| Period | 1-Step `dm` KS | 1-Step `sp` KS | `P(dm=0)` Gen (Real) | 64s Price KS | 64s Vol KS | 64s CRPS 60s (Cov80) | 30m Final Price KS | 30m Depth Drift | 30m Spread Drift | Real 64s RV Med (Train Pct) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Test (June) | 0.0087 | 0.0138 | 0.868 (0.877) | 0.0426 | 0.1119 | 0.698 (0.935) | 0.3719 | 1.190 | 6.145 | 1.73 (48.6%) |
| Stress (April) | 0.0321 | 0.0168 | 0.649 (0.609) | 0.0761 | 0.1152 | 2.269 (0.820) | 0.2748 | 1.950 | 5.050 | 3.39 (93.5%) |

## 5. Extra Realism Checks

_Stylized facts computed on `1h` long rollouts (June test, April stress on `30min` rollouts); VSTOXX correlations computed on 64 s block rollouts._

### 5.1 Signature Plot (Realised Variance per Second)

| Interval | Test Real RV/s | Test Gen RV/s | Test Ratio (Gen/Real) | April Real RV/s | April Gen RV/s | April Ratio (Gen/Real) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2s | 0.05350 | 0.12139 | 2.269 | 0.43831 | 0.16953 | 0.387 |
| 4s | 0.04771 | 0.12122 | 2.541 | 0.45340 | 0.16895 | 0.373 |
| 10s | 0.04072 | 0.12172 | 2.989 | 0.48578 | 0.17112 | 0.352 |
| 30s | 0.03522 | 0.12504 | 3.550 | 0.52248 | 0.17865 | 0.342 |
| 60s | 0.03217 | 0.13172 | 4.095 | 0.55296 | 0.18976 | 0.343 |
| 120s | 0.03075 | 0.14456 | 4.702 | 0.61113 | 0.21120 | 0.346 |
| 300s | 0.02859 | 0.18384 | 6.430 | 0.59664 | 0.26740 | 0.448 |

_Test intervals inside the 0.80–1.25 ratio band: 0/7._

### 5.2 Average Book Shape & Level-1 Queue (Test)

- **Level-1 queue**: KS = `0.4573`, W1 = `195.22` lots; L1 queue p10/p50/p90 real = 51/176/312, gen = 5/360/690 lots
- **April Level-1 queue**: KS = `0.4377`, W1 = `218.25` lots

| Level | Bid Real (lots) | Bid Gen (lots) | Bid Gen/Real | Ask Real (lots) | Ask Gen (lots) | Ask Gen/Real |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| L1 | 181.6 | 563.4 | 3.103 | 179.4 | 145.2 | 0.809 |
| L2 | 365.8 | 118.5 | 0.324 | 365.2 | 17.7 | 0.048 |
| L3 | 374.6 | 247.6 | 0.661 | 373.4 | 311.1 | 0.833 |
| L4 | 349.8 | 700.2 | 2.002 | 352.0 | 834.0 | 2.369 |
| L5 | 333.1 | 93.2 | 0.280 | 332.1 | 21.0 | 0.063 |
| L6 | 318.8 | 724.1 | 2.271 | 314.6 | 830.7 | 2.640 |
| L7 | 301.2 | 769.4 | 2.555 | 302.0 | 38.0 | 0.126 |
| L8 | 282.8 | 41.8 | 0.148 | 281.7 | 809.1 | 2.872 |
| L9 | 278.6 | 285.7 | 1.025 | 278.2 | 164.3 | 0.591 |
| L10 | 279.1 | 846.1 | 3.032 | 272.4 | 36.8 | 0.135 |

### 5.3 Intraday Seasonality (Test, UTC Buckets)

| UTC Bucket | Vol RMS Real | Vol RMS Gen | Spread Real | Spread Gen | Depth Real (lots) | Depth Gen (lots) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 07:30-09:30 | 0.3389 | 0.5005 | 1.0205 | 5.9377 | 5302.4 | 7575.0 |
| 09:30-11:30 | 0.2914 | 0.4939 | 1.0176 | 6.5027 | 6004.9 | 7573.8 |
| 11:30-13:30 | 0.3080 | 0.4914 | 1.0170 | 6.6932 | 6237.4 | 7639.6 |
| 13:30-15:00 | 0.3951 | 0.4837 | 1.0134 | 7.8029 | 7052.6 | 7597.3 |

### 5.4 VSTOXX Cross-Market Link (64 s Blocks)

| Period | Valid Starts | Spearman(VSTOXX, 64s RV) Real | Spearman(VSTOXX, 64s RV) Gen | Spearman(VSTOXX, Spread) Real | Spearman(VSTOXX, Spread) Gen |
| --- | ---: | ---: | ---: | ---: | ---: |
| Test (June) | 470 | +0.139 | +0.187 | +0.226 | +0.251 |
| Stress (April) | 477 | +0.668 | +0.702 | +0.400 | +0.714 |
