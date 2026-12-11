# LOB GAN Evaluation — Split A (1s)

- **Config**: `sample6m_1s_markov`
- **Run**: `sample6m_1s_markov_cn0p05_splitA_s42_20261201_172515` (`best.pt`, step `36,000`, val score `0.2176`, seed `42`)
- **Parameters**: 2,165,806 (history GRU 0, G 1,307,181, D 858,625)
- **Simulation speed**: 0.49 ms / 64 s block (~0.21 s / full session batched)

## 1. Baselines vs LOB GAN — Validation & Test One-Step Realism

| Model | Val Score | Val `dm` KS | Val `spread` KS | Test `dm` KS | Test `spread` KS | Test `dv_a1` KS | `P(dm=0)` Gen (Real) | `dv` Adj Corr | Rollout Proj % | Rollout Invalid % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Persistence | 0.6360 | 0.0383 | **0.0005** | 0.0394 | **0.0001** | 0.3960 | 1.000 (0.921) | -0.000 (-0.304) | **0.00%** | **0.0%** |
| Gaussian VAR(1) | 0.3288 | 0.0172 | 0.0123 | 0.0191 | 0.0157 | 0.2379 | 0.895 (0.921) | **-0.276** (-0.304) | 0.98% | 0.8% |
| k-NN (k=50) | **0.1659** | **0.0055** | 0.0023 | **0.0060** | 0.0008 | 0.2494 | 0.932 (0.921) | +0.252 (-0.304) | **0.00%** | **0.0%** |
| LOB GAN (sample6m_1s_markov, step 36,000) | 0.2176 | 0.0068 | 0.0084 | 0.0068 | 0.0070 | **0.1189** | **0.915** (0.921) | **-0.276** (-0.304) | 0.90% | 28.4% |

## 2. Baselines vs LOB GAN — Test 64 s Block Realism & Forecasting (June)

| Model | Price KS | Price W1 | Price KL | Price JS | Vol KS | Vol W1 | Vol KL | Vol JS | 64s Ret KS | `|r|` ACF MAE | CRPS 2s / 10s / 60s | Cov80 2s / 10s / 60s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Persistence | 0.1434 | 0.3726 | 4.2089 | 0.1213 | **0.0392** | **3.58** | 0.5471 | 0.0567 | 0.3600 | 0.0611 | 0.150 / 0.340 / 0.943 | **0.845** / **0.685** / 0.355 |
| Gaussian VAR(1) | 0.0693 | 0.2160 | 0.0842 | 0.0179 | 0.0938 | 15.05 | 0.0916 | 0.0186 | 0.1200 | 0.0597 | 0.132 / 0.304 / 0.797 | 0.935 / 0.980 / 0.975 |
| k-NN (k=50) | 0.0290 | 0.0787 | **0.0092** | **0.0023** | 0.0807 | 11.80 | 0.1910 | 0.0327 | 0.0767 | 0.0427 | 0.135 / **0.275** / **0.732** | 0.880 / 0.935 / **0.900** |
| LOB GAN (sample6m_1s_markov, step 36,000) | **0.0236** | **0.0486** | 0.0104 | 0.0028 | 0.0435 | 6.90 | **0.0440** | **0.0104** | **0.0210** | **0.0279** | **0.130** / 0.280 / **0.732** | 0.905 / 0.925 / 0.905 |

_LOB GAN 95% bootstrap CIs (over test contexts): Price KS = 0.0236 [0.0189, 0.0370], Volume KS = 0.0435 [0.0450, 0.0553]._

## 3. Long-Horizon Stability — Test (June)

| Horizon | Final-64s Price KS | Final-64s Vol KS | Horizon Ret KS | Horizon Ret Std (Gen / Real) | Depth Drift (End/Start) | Spread Drift (End/Start) | Proj % | Blow-up / Collapse |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64s | 0.0236 | 0.0435 | 0.0210 | 1.58 / 1.57 | 0.997 | 1.001 | 0.90% | 0 / 0 (of 4000) |
| 5min | 0.0312 | 0.0840 | 0.0813 | 7.30 / 3.22 | 0.994 | 1.002 | 0.93% | 0 / 1 (of 800) |
| 30min | 0.0294 | 0.1168 | 0.1375 | 20.14 / 6.69 | 1.043 | 1.001 | 0.94% | 0 / 1 (of 800) |
| 1h | 0.0556 | 0.0836 | 0.1562 | 30.09 / 10.32 | 1.039 | 1.003 | 0.96% | 0 / 0 (of 800) |

## 4. April Stress Test (2025-03-31 to 2025-04-17) vs Test (June)

| Period | 1-Step `dm` KS | 1-Step `sp` KS | `P(dm=0)` Gen (Real) | 64s Price KS | 64s Vol KS | 64s CRPS 60s (Cov80) | 30m Final Price KS | 30m Depth Drift | 30m Spread Drift | Real 64s RV Med (Train Pct) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Test (June) | 0.0068 | 0.0070 | 0.915 (0.921) | 0.0236 | 0.0435 | 0.732 (0.905) | 0.0294 | 1.043 | 1.001 | 1.73 (42.9%) |
| Stress (April) | 0.0095 | 0.0078 | 0.722 (0.713) | 0.0304 | 0.0858 | 2.531 (0.800) | 0.1061 | 0.887 | 1.044 | 3.72 (94.0%) |

## 5. Extra Realism Checks

_Stylized facts computed on `1h` long rollouts (June test, April stress on `30min` rollouts); VSTOXX correlations computed on 64 s block rollouts._

### 5.1 Signature Plot (Realised Variance per Second)

| Interval | Test Real RV/s | Test Gen RV/s | Test Ratio (Gen/Real) | April Real RV/s | April Gen RV/s | April Ratio (Gen/Real) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2s | 0.05407 | 0.10756 | 1.989 | 0.43271 | 0.70651 | 1.633 |
| 4s | 0.04834 | 0.10389 | 2.149 | 0.44238 | 0.76679 | 1.733 |
| 10s | 0.04082 | 0.09903 | 2.426 | 0.46327 | 0.88452 | 1.909 |
| 30s | 0.03539 | 0.10300 | 2.910 | 0.52106 | 1.29451 | 2.484 |
| 60s | 0.03359 | 0.11998 | 3.572 | 0.58963 | 1.89582 | 3.215 |
| 120s | 0.03099 | 0.14129 | 4.560 | 0.58684 | 2.96205 | 5.047 |
| 300s | 0.02988 | 0.17408 | 5.827 | 0.59262 | 5.09697 | 8.601 |

_Test intervals inside the 0.80–1.25 ratio band: 0/7._

### 5.2 Average Book Shape & Level-1 Queue (Test)

- **Level-1 queue**: KS = `0.0513`, W1 = `13.65` lots; L1 queue p10/p50/p90 real = 51/177/313, gen = 42/171/343 lots
- **April Level-1 queue**: KS = `0.1650`, W1 = `13.25` lots

| Level | Bid Real (lots) | Bid Gen (lots) | Bid Gen/Real | Ask Real (lots) | Ask Gen (lots) | Ask Gen/Real |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| L1 | 181.7 | 177.7 | 0.978 | 179.9 | 190.4 | 1.058 |
| L2 | 366.0 | 362.7 | 0.991 | 365.6 | 363.6 | 0.995 |
| L3 | 374.9 | 379.8 | 1.013 | 373.5 | 364.7 | 0.976 |
| L4 | 350.0 | 366.2 | 1.046 | 352.2 | 348.9 | 0.991 |
| L5 | 333.2 | 350.3 | 1.051 | 332.3 | 331.4 | 0.997 |
| L6 | 319.0 | 327.2 | 1.026 | 314.6 | 307.5 | 0.977 |
| L7 | 301.5 | 313.9 | 1.041 | 301.9 | 290.4 | 0.962 |
| L8 | 283.0 | 289.5 | 1.023 | 281.8 | 265.8 | 0.943 |
| L9 | 278.9 | 281.1 | 1.008 | 278.4 | 261.8 | 0.940 |
| L10 | 279.3 | 284.4 | 1.018 | 272.6 | 270.9 | 0.994 |

### 5.3 Intraday Seasonality (Test, UTC Buckets)

| UTC Bucket | Vol RMS Real | Vol RMS Gen | Spread Real | Spread Gen | Depth Real (lots) | Depth Gen (lots) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 07:30-09:30 | 0.2537 | 0.4703 | 1.0215 | 1.0442 | 5304.6 | 5352.7 |
| 09:30-11:30 | 0.2183 | 0.2482 | 1.0177 | 1.0287 | 6004.1 | 6221.5 |
| 11:30-13:30 | 0.2309 | 0.2937 | 1.0178 | 1.0350 | 6237.8 | 6381.4 |
| 13:30-15:00 | 0.3004 | 0.3452 | 1.0132 | 1.0454 | 7050.4 | 6434.5 |

### 5.4 VSTOXX Cross-Market Link (64 s Blocks)

| Period | Valid Starts | Spearman(VSTOXX, 64s RV) Real | Spearman(VSTOXX, 64s RV) Gen | Spearman(VSTOXX, Spread) Real | Spearman(VSTOXX, Spread) Gen |
| --- | ---: | ---: | ---: | ---: | ---: |
| Test (June) | 470 | +0.111 | +0.272 | +0.140 | +0.236 |
| Stress (April) | 478 | +0.678 | +0.760 | +0.486 | +0.734 |
