# LOB GAN Evaluation — Split A (2s)

- **Config**: `sample6m_2s_markov_noctx`
- **Run**: `sample6m_2s_markov_noctx_splitA_s42_20261201_012356` (`best.pt`, step `4,000`, val score `0.3456`, seed `42`)
- **Parameters**: 2,159,662 (history GRU 0, G 1,305,133, D 854,529)
- **Simulation speed**: 0.23 ms / 64 s block (~0.10 s / full session batched)

## 1. Baselines vs LOB GAN — Validation & Test One-Step Realism

| Model | Val Score | Val `dm` KS | Val `spread` KS | Test `dm` KS | Test `spread` KS | Test `dv_a1` KS | `P(dm=0)` Gen (Real) | `dv` Adj Corr | Rollout Proj % | Rollout Invalid % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Persistence | 0.7483 | 0.0621 | **0.0006** | 0.0614 | **0.0007** | 0.4592 | 1.000 (0.877) | +0.002 (-0.301) | 0.01% | 0.2% |
| Gaussian VAR(1) | 0.4081 | 0.0500 | 0.0130 | 0.0562 | 0.0158 | 0.1838 | 0.787 (0.877) | **-0.278** (-0.301) | 1.19% | 0.8% |
| k-NN (k=50) | **0.1201** | 0.0103 | 0.0081 | **0.0108** | 0.0048 | 0.1928 | **0.885** (0.877) | +0.252 (-0.301) | **0.00%** | **0.0%** |
| LOB GAN (sample6m_2s_markov_noctx, step 4,000) | 0.3456 | **0.0100** | 0.0238 | 0.0151 | 0.0224 | **0.0829** | 0.863 (0.877) | **-0.278** (-0.301) | 2.12% | 47.7% |

## 2. Baselines vs LOB GAN — Test 64 s Block Realism & Forecasting (June)

| Model | Price KS | Price W1 | Price KL | Price JS | Vol KS | Vol W1 | Vol KL | Vol JS | 64s Ret KS | `|r|` ACF MAE | CRPS 2s / 10s / 60s | Cov80 2s / 10s / 60s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Persistence | 0.1781 | 0.4523 | 5.1898 | 0.1501 | **0.0422** | **3.59** | 0.5239 | 0.0529 | 0.3700 | 0.0445 | 0.105 / 0.425 / 0.902 | **0.885** / 0.605 / 0.370 |
| Gaussian VAR(1) | 0.0917 | 0.2974 | 0.1130 | 0.0257 | 0.0673 | 11.03 | **0.0859** | **0.0165** | 0.1445 | 0.0441 | 0.100 / 0.351 / 0.781 | 0.975 / 0.960 / 0.985 |
| k-NN (k=50) | **0.0247** | **0.0645** | **0.0115** | **0.0030** | 0.0815 | 12.30 | 0.1738 | 0.0314 | **0.0483** | 0.0229 | **0.096** / 0.342 / **0.691** | 0.915 / **0.890** / **0.910** |
| LOB GAN (sample6m_2s_markov_noctx, step 4,000) | 0.0732 | 0.2411 | 0.0644 | 0.0180 | 0.1631 | 28.03 | 0.1306 | 0.0344 | 0.1442 | **0.0180** | 0.097 / **0.340** / 0.767 | 0.920 / 0.930 / 0.980 |

_LOB GAN 95% bootstrap CIs (over test contexts): Price KS = 0.0732 [0.0609, 0.0867], Volume KS = 0.1631 [0.1592, 0.1735]._

## 3. Long-Horizon Stability — Test (June)

| Horizon | Final-64s Price KS | Final-64s Vol KS | Horizon Ret KS | Horizon Ret Std (Gen / Real) | Depth Drift (End/Start) | Spread Drift (End/Start) | Proj % | Blow-up / Collapse |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64s | 0.0732 | 0.1631 | 0.1442 | 2.32 / 1.47 | 0.952 | 1.023 | 2.12% | 0 / 3 (of 4000) |
| 5min | 0.2662 | 0.6054 | 0.6238 | 6.20 / 3.31 | 1.141 | 1.049 | 4.96% | 0 / 252 (of 800) |
| 30min | 0.2844 | 0.7525 | 0.9500 | 29.12 / 6.54 | 1.078 | 1.178 | 13.94% | 0 / 406 (of 800) |
| 1h | 0.3244 | 0.7515 | 0.9650 | 70.69 / 10.38 | 1.206 | 1.194 | 16.28% | 0 / 560 (of 800) |

## 4. April Stress Test (2025-03-31 to 2025-04-17) vs Test (June)

| Period | 1-Step `dm` KS | 1-Step `sp` KS | `P(dm=0)` Gen (Real) | 64s Price KS | 64s Vol KS | 64s CRPS 60s (Cov80) | 30m Final Price KS | 30m Depth Drift | 30m Spread Drift | Real 64s RV Med (Train Pct) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Test (June) | 0.0151 | 0.0224 | 0.863 (0.877) | 0.0732 | 0.1631 | 0.767 (0.980) | 0.2844 | 1.078 | 1.178 | 1.73 (48.6%) |
| Stress (April) | 0.0910 | 0.0138 | 0.758 (0.609) | 0.1038 | 0.0980 | 2.220 (0.695) | 0.1865 | 1.718 | 1.141 | 3.39 (93.5%) |

## 5. Extra Realism Checks

_Stylized facts computed on `1h` long rollouts (June test, April stress on `30min` rollouts); VSTOXX correlations computed on 64 s block rollouts._

### 5.1 Signature Plot (Realised Variance per Second)

| Interval | Test Real RV/s | Test Gen RV/s | Test Ratio (Gen/Real) | April Real RV/s | April Gen RV/s | April Ratio (Gen/Real) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2s | 0.05350 | 0.10336 | 1.932 | 0.43831 | 0.11173 | 0.255 |
| 4s | 0.04771 | 0.10721 | 2.247 | 0.45340 | 0.11380 | 0.251 |
| 10s | 0.04072 | 0.11910 | 2.925 | 0.48578 | 0.11955 | 0.246 |
| 30s | 0.03522 | 0.15847 | 4.499 | 0.52248 | 0.14056 | 0.269 |
| 60s | 0.03217 | 0.21698 | 6.745 | 0.55296 | 0.17461 | 0.316 |
| 120s | 0.03075 | 0.33480 | 10.889 | 0.61113 | 0.24315 | 0.398 |
| 300s | 0.02859 | 0.68515 | 23.964 | 0.59664 | 0.44310 | 0.743 |

_Test intervals inside the 0.80–1.25 ratio band: 0/7._

### 5.2 Average Book Shape & Level-1 Queue (Test)

- **Level-1 queue**: KS = `0.4695`, W1 = `136.05` lots; L1 queue p10/p50/p90 real = 51/176/312, gen = 1/26/604 lots
- **April Level-1 queue**: KS = `0.3517`, W1 = `74.96` lots

| Level | Bid Real (lots) | Bid Gen (lots) | Bid Gen/Real | Ask Real (lots) | Ask Gen (lots) | Ask Gen/Real |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| L1 | 181.6 | 279.8 | 1.541 | 179.4 | 71.8 | 0.400 |
| L2 | 365.8 | 67.3 | 0.184 | 365.2 | 351.9 | 0.964 |
| L3 | 374.6 | 544.4 | 1.453 | 373.4 | 211.6 | 0.567 |
| L4 | 349.8 | 43.5 | 0.124 | 352.0 | 264.2 | 0.751 |
| L5 | 333.1 | 62.0 | 0.186 | 332.1 | 117.1 | 0.353 |
| L6 | 318.8 | 643.2 | 2.017 | 314.6 | 572.3 | 1.819 |
| L7 | 301.2 | 24.0 | 0.080 | 302.0 | 526.7 | 1.744 |
| L8 | 282.8 | 297.1 | 1.051 | 281.7 | 748.4 | 2.657 |
| L9 | 278.6 | 410.6 | 1.473 | 278.2 | 43.9 | 0.158 |
| L10 | 279.1 | 617.9 | 2.214 | 272.4 | 632.8 | 2.323 |

### 5.3 Intraday Seasonality (Test, UTC Buckets)

| UTC Bucket | Vol RMS Real | Vol RMS Gen | Spread Real | Spread Gen | Depth Real (lots) | Depth Gen (lots) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 07:30-09:30 | 0.3389 | 0.4613 | 1.0205 | 1.2438 | 5302.4 | 6414.3 |
| 09:30-11:30 | 0.2914 | 0.4567 | 1.0176 | 1.2559 | 6004.9 | 6603.1 |
| 11:30-13:30 | 0.3080 | 0.4527 | 1.0170 | 1.2108 | 6237.4 | 6547.2 |
| 13:30-15:00 | 0.3951 | 0.4467 | 1.0134 | 1.2271 | 7052.6 | 6510.6 |

### 5.4 VSTOXX Cross-Market Link (64 s Blocks)

| Period | Valid Starts | Spearman(VSTOXX, 64s RV) Real | Spearman(VSTOXX, 64s RV) Gen | Spearman(VSTOXX, Spread) Real | Spearman(VSTOXX, Spread) Gen |
| --- | ---: | ---: | ---: | ---: | ---: |
| Test (June) | 470 | +0.139 | -0.046 | +0.226 | +0.195 |
| Stress (April) | 477 | +0.668 | +0.025 | +0.400 | +0.644 |
