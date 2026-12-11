# LOB GAN Evaluation — Split A (2s)

- **Config**: `sample6m_2s_cn0p05_flowfix_gapz`
- **Run**: `sample6m_2s_cn0p05_flowfix_gapz_splitA_s42_20261208_232438` (`best.pt`, step `40,000`, val score `0.1319`, seed `42`)
- **Parameters**: 2,331,310 (history GRU 67,200, G 1,339,949, D 924,161)
- **Simulation speed**: 1.27 ms / 64 s block (~0.54 s / full session batched)

## 1. Baselines vs LOB GAN — Validation & Test One-Step Realism

| Model | Val Score | Val `dm` KS | Val `spread` KS | Test `dm` KS | Test `spread` KS | Test `dv_a1` KS | `P(dm=0)` Gen (Real) | `dv` Adj Corr | Rollout Proj % | Rollout Invalid % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Persistence | 0.7483 | 0.0621 | **0.0006** | 0.0614 | **0.0007** | 0.4592 | 1.000 (0.877) | +0.002 (-0.301) | **0.00%** | 0.1% |
| Gaussian VAR(1) | 0.4100 | 0.0499 | 0.0130 | 0.0561 | 0.0158 | 0.1840 | 0.787 (0.877) | -0.278 (-0.301) | 1.19% | 0.9% |
| k-NN (k=50) | **0.1273** | 0.0101 | 0.0080 | 0.0105 | 0.0031 | 0.1925 | 0.884 (0.877) | +0.251 (-0.301) | 0.01% | **0.0%** |
| LOB GAN (sample6m_2s_cn0p05_flowfix_gapz, step 40,000) | 0.1319 | **0.0042** | 0.0087 | **0.0071** | 0.0085 | **0.0626** | **0.873** (0.877) | **-0.298** (-0.301) | 0.52% | 14.5% |

## 2. Baselines vs LOB GAN — Test 64 s Block Realism & Forecasting (June)

| Model | Price KS | Price W1 | Price KL | Price JS | Vol KS | Vol W1 | Vol KL | Vol JS | 64s Ret KS | `|r|` ACF MAE | CRPS 2s / 10s / 60s | Cov80 2s / 10s / 60s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Persistence | 0.1725 | 0.4429 | 5.1548 | 0.1485 | **0.0353** | **2.18** | 0.2262 | 0.0340 | 0.3500 | 0.0459 | 0.105 / 0.425 / 0.902 | **0.885** / 0.605 / 0.370 |
| Gaussian VAR(1) | 0.0841 | 0.3091 | 0.1147 | 0.0267 | 0.0643 | 10.78 | 0.0589 | 0.0120 | 0.1289 | 0.0447 | 0.099 / 0.350 / 0.777 | 0.975 / 0.965 / 0.980 |
| k-NN (k=50) | **0.0158** | **0.0377** | **0.0042** | **0.0011** | 0.0853 | 13.08 | 0.1649 | 0.0285 | **0.0362** | **0.0227** | **0.092** / 0.339 / **0.688** | 0.925 / **0.915** / 0.920 |
| LOB GAN (sample6m_2s_cn0p05_flowfix_gapz, step 40,000) | 0.0252 | 0.0739 | 0.0104 | 0.0028 | 0.0547 | 8.35 | **0.0264** | **0.0068** | 0.0443 | 0.0262 | 0.093 / **0.328** / 0.708 | 0.945 / 0.925 / **0.910** |

_LOB GAN 95% bootstrap CIs (over test contexts): Price KS = 0.0252 [0.0222, 0.0329], Volume KS = 0.0547 [0.0538, 0.0582]._

## 3. Long-Horizon Stability — Test (June)

| Horizon | Final-64s Price KS | Final-64s Vol KS | Horizon Ret KS | Horizon Ret Std (Gen / Real) | Depth Drift (End/Start) | Spread Drift (End/Start) | Proj % | Blow-up / Collapse |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64s | 0.0252 | 0.0547 | 0.0443 | 1.83 / 1.53 | 0.978 | 1.015 | 0.52% | 0 / 7 (of 40000) |
| 5min | 0.0778 | 0.2478 | 0.1375 | 4.88 / 3.19 | 0.909 | 1.027 | 0.66% | 0 / 12 (of 4000) |
| 30min | 0.2528 | 0.4742 | 0.4233 | 39.81 / 7.32 | 0.659 | 1.403 | 5.03% | 0 / 717 (of 4000) |
| 1h | 0.3326 | 0.5910 | 0.4605 | 79.47 / 10.13 | 0.546 | 1.607 | 9.32% | 0 / 1151 (of 4000) |

## 4. April Stress Test (2025-03-31 to 2025-04-17) vs Test (June)

| Period | 1-Step `dm` KS | 1-Step `sp` KS | `P(dm=0)` Gen (Real) | 64s Price KS | 64s Vol KS | 64s CRPS 60s (Cov80) | 30m Final Price KS | 30m Depth Drift | 30m Spread Drift | Real 64s RV Med (Train Pct) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Test (June) | 0.0071 | 0.0085 | 0.873 (0.877) | 0.0252 | 0.0547 | 0.708 (0.910) | 0.2528 | 0.659 | 1.403 | 1.73 (48.6%) |
| Stress (April) | 0.0327 | 0.0204 | 0.580 (0.609) | 0.0924 | 0.2046 | 2.457 (0.870) | 0.3624 | 0.524 | 1.621 | 3.46 (94.3%) |

