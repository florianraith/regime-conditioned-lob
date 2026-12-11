# LOB GAN Evaluation — Split A (1s)

- **Config**: `sample6m_1s_markov_cn0p05_flowfix`
- **Run**: `sample6m_1s_markov_cn0p05_flowfix_splitA_s42_20261203_113054` (`best.pt`, step `60,000`, val score `0.1420`, seed `42`)
- **Parameters**: 2,165,806 (history GRU 0, G 1,307,181, D 858,625)
- **Simulation speed**: 0.49 ms / 64 s block (~0.21 s / full session batched)

## 1. Baselines vs LOB GAN — Validation & Test One-Step Realism

| Model | Val Score | Val `dm` KS | Val `spread` KS | Test `dm` KS | Test `spread` KS | Test `dv_a1` KS | `P(dm=0)` Gen (Real) | `dv` Adj Corr | Rollout Proj % | Rollout Invalid % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Persistence | 0.6360 | 0.0383 | **0.0005** | 0.0394 | **0.0001** | 0.3960 | 1.000 (0.921) | -0.000 (-0.304) | **0.00%** | **0.0%** |
| Gaussian VAR(1) | 0.3288 | 0.0172 | 0.0123 | 0.0191 | 0.0157 | 0.2379 | 0.895 (0.921) | -0.276 (-0.304) | 0.98% | 0.8% |
| k-NN (k=50) | 0.1659 | **0.0055** | 0.0023 | **0.0060** | 0.0008 | 0.2494 | 0.932 (0.921) | +0.252 (-0.304) | **0.00%** | **0.0%** |
| LOB GAN (sample6m_1s_markov_cn0p05_flowfix, step 60,000) | **0.1420** | 0.0071 | 0.0082 | 0.0085 | 0.0070 | **0.1183** | **0.914** (0.921) | **-0.287** (-0.304) | 0.48% | 15.5% |

## 2. Baselines vs LOB GAN — Test 64 s Block Realism & Forecasting (June)

| Model | Price KS | Price W1 | Price KL | Price JS | Vol KS | Vol W1 | Vol KL | Vol JS | 64s Ret KS | `|r|` ACF MAE | CRPS 2s / 10s / 60s | Cov80 2s / 10s / 60s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Persistence | 0.1434 | 0.3726 | 4.2089 | 0.1213 | **0.0392** | **3.58** | 0.5471 | 0.0567 | 0.3600 | 0.0611 | 0.150 / 0.340 / 0.943 | **0.845** / **0.685** / 0.355 |
| Gaussian VAR(1) | 0.0693 | 0.2160 | 0.0842 | 0.0179 | 0.0938 | 15.05 | 0.0916 | 0.0186 | 0.1200 | 0.0597 | 0.132 / 0.304 / 0.797 | 0.935 / 0.980 / 0.975 |
| k-NN (k=50) | 0.0290 | 0.0787 | **0.0092** | **0.0023** | 0.0807 | 11.80 | 0.1910 | 0.0327 | 0.0767 | 0.0427 | 0.135 / 0.275 / **0.732** | 0.880 / 0.935 / 0.900 |
| LOB GAN (sample6m_1s_markov_cn0p05_flowfix, step 60,000) | **0.0201** | **0.0443** | 0.0112 | 0.0030 | 0.0413 | 6.89 | **0.0453** | **0.0105** | **0.0260** | **0.0266** | **0.129** / **0.273** / 0.736 | 0.910 / 0.935 / **0.895** |

_LOB GAN 95% bootstrap CIs (over test contexts): Price KS = 0.0201 [0.0167, 0.0305], Volume KS = 0.0413 [0.0423, 0.0506]._

## 3. Long-Horizon Stability — Test (June)

| Horizon | Final-64s Price KS | Final-64s Vol KS | Horizon Ret KS | Horizon Ret Std (Gen / Real) | Depth Drift (End/Start) | Spread Drift (End/Start) | Proj % | Blow-up / Collapse |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64s | 0.0201 | 0.0413 | 0.0260 | 1.55 / 1.57 | 0.996 | 1.002 | 0.48% | 0 / 0 (of 4000) |
| 5min | 0.0293 | 0.0848 | 0.0637 | 4.01 / 3.22 | 0.994 | 1.007 | 0.49% | 0 / 0 (of 800) |
| 30min | 0.0279 | 0.1282 | 0.1512 | 10.89 / 6.69 | 1.039 | 1.001 | 0.49% | 0 / 0 (of 800) |
| 1h | 0.0434 | 0.1057 | 0.1363 | 17.50 / 10.32 | 1.046 | 1.002 | 0.50% | 0 / 0 (of 800) |

## 4. April Stress Test (2025-03-31 to 2025-04-17) vs Test (June)

| Period | 1-Step `dm` KS | 1-Step `sp` KS | `P(dm=0)` Gen (Real) | 64s Price KS | 64s Vol KS | 64s CRPS 60s (Cov80) | 30m Final Price KS | 30m Depth Drift | 30m Spread Drift | Real 64s RV Med (Train Pct) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Test (June) | 0.0085 | 0.0070 | 0.914 (0.921) | 0.0201 | 0.0413 | 0.736 (0.895) | 0.0279 | 1.039 | 1.001 | 1.73 (42.9%) |
| Stress (April) | 0.0333 | 0.0135 | 0.684 (0.713) | 0.0366 | 0.1112 | 2.382 (0.805) | 0.0850 | 0.961 | 1.003 | 3.72 (94.0%) |

## 5. Extra Realism Checks

_Stylized facts computed on `1h` long rollouts (June test, April stress on `30min` rollouts); VSTOXX correlations computed on 64 s block rollouts._

### 5.1 Signature Plot (Realised Variance per Second)

| Interval | Test Real RV/s | Test Gen RV/s | Test Ratio (Gen/Real) | April Real RV/s | April Gen RV/s | April Ratio (Gen/Real) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2s | 0.05407 | 0.08153 | 1.508 | 0.43271 | 0.59424 | 1.373 |
| 4s | 0.04834 | 0.07510 | 1.554 | 0.44238 | 0.59730 | 1.350 |
| 10s | 0.04082 | 0.06776 | 1.660 | 0.46327 | 0.61278 | 1.323 |
| 30s | 0.03539 | 0.06213 | 1.755 | 0.52106 | 0.69371 | 1.331 |
| 60s | 0.03359 | 0.06009 | 1.789 | 0.58963 | 0.80360 | 1.363 |
| 120s | 0.03099 | 0.06000 | 1.936 | 0.58684 | 1.02597 | 1.748 |
| 300s | 0.02988 | 0.06331 | 2.119 | 0.59262 | 1.64885 | 2.782 |

_Test intervals inside the 0.80–1.25 ratio band: 0/7._

### 5.2 Average Book Shape & Level-1 Queue (Test)

- **Level-1 queue**: KS = `0.0513`, W1 = `9.01` lots; L1 queue p10/p50/p90 real = 51/177/313, gen = 41/166/320 lots
- **April Level-1 queue**: KS = `0.1560`, W1 = `13.42` lots

| Level | Bid Real (lots) | Bid Gen (lots) | Bid Gen/Real | Ask Real (lots) | Ask Gen (lots) | Ask Gen/Real |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| L1 | 181.7 | 167.6 | 0.923 | 179.9 | 182.1 | 1.012 |
| L2 | 366.0 | 352.4 | 0.963 | 365.6 | 355.9 | 0.973 |
| L3 | 374.9 | 374.9 | 1.000 | 373.5 | 368.9 | 0.988 |
| L4 | 350.0 | 352.9 | 1.008 | 352.2 | 350.8 | 0.996 |
| L5 | 333.2 | 338.6 | 1.016 | 332.3 | 337.5 | 1.016 |
| L6 | 319.0 | 325.5 | 1.020 | 314.6 | 320.9 | 1.020 |
| L7 | 301.5 | 311.5 | 1.033 | 301.9 | 306.5 | 1.015 |
| L8 | 283.0 | 295.6 | 1.044 | 281.8 | 289.3 | 1.026 |
| L9 | 278.9 | 292.2 | 1.048 | 278.4 | 279.2 | 1.003 |
| L10 | 279.3 | 293.6 | 1.051 | 272.6 | 278.7 | 1.023 |

### 5.3 Intraday Seasonality (Test, UTC Buckets)

| UTC Bucket | Vol RMS Real | Vol RMS Gen | Spread Real | Spread Gen | Depth Real (lots) | Depth Gen (lots) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 07:30-09:30 | 0.2537 | 0.3598 | 1.0215 | 1.0375 | 5304.6 | 5899.1 |
| 09:30-11:30 | 0.2183 | 0.2438 | 1.0177 | 1.0322 | 6004.1 | 6050.2 |
| 11:30-13:30 | 0.2309 | 0.2768 | 1.0178 | 1.0383 | 6237.8 | 6247.1 |
| 13:30-15:00 | 0.3004 | 0.3377 | 1.0132 | 1.0443 | 7050.4 | 6580.9 |

### 5.4 VSTOXX Cross-Market Link (64 s Blocks)

| Period | Valid Starts | Spearman(VSTOXX, 64s RV) Real | Spearman(VSTOXX, 64s RV) Gen | Spearman(VSTOXX, Spread) Real | Spearman(VSTOXX, Spread) Gen |
| --- | ---: | ---: | ---: | ---: | ---: |
| Test (June) | 470 | +0.111 | +0.250 | +0.140 | +0.282 |
| Stress (April) | 478 | +0.678 | +0.805 | +0.486 | +0.468 |
