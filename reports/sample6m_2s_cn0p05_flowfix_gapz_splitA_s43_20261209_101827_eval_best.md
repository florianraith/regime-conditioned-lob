# LOB GAN Evaluation — Split A (2s)

- **Config**: `sample6m_2s_cn0p05_flowfix_gapz`
- **Run**: `sample6m_2s_cn0p05_flowfix_gapz_splitA_s43_20261209_101827` (`best.pt`, step `10,000`, val score `0.1811`, seed `43`)
- **Parameters**: 2,331,310 (history GRU 67,200, G 1,339,949, D 924,161)
- **Simulation speed**: 1.25 ms / 64 s block (~0.53 s / full session batched)

## 1. Baselines vs LOB GAN — Validation & Test One-Step Realism

| Model | Val Score | Val `dm` KS | Val `spread` KS | Test `dm` KS | Test `spread` KS | Test `dv_a1` KS | `P(dm=0)` Gen (Real) | `dv` Adj Corr | Rollout Proj % | Rollout Invalid % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Persistence | 0.7483 | 0.0621 | **0.0006** | 0.0614 | **0.0007** | 0.4592 | 1.000 (0.877) | +0.002 (-0.301) | **0.00%** | 0.1% |
| Gaussian VAR(1) | 0.4100 | 0.0499 | 0.0130 | 0.0561 | 0.0158 | 0.1840 | 0.787 (0.877) | **-0.278** (-0.301) | 1.19% | 0.9% |
| k-NN (k=50) | **0.1273** | **0.0101** | 0.0080 | **0.0105** | 0.0031 | 0.1925 | **0.884** (0.877) | +0.251 (-0.301) | 0.01% | **0.0%** |
| LOB GAN (sample6m_2s_cn0p05_flowfix_gapz, step 10,000) | 0.1811 | 0.0106 | 0.0221 | 0.0141 | 0.0198 | **0.0942** | 0.860 (0.877) | **-0.278** (-0.301) | 0.92% | 20.1% |

## 2. Baselines vs LOB GAN — Test 64 s Block Realism & Forecasting (June)

| Model | Price KS | Price W1 | Price KL | Price JS | Vol KS | Vol W1 | Vol KL | Vol JS | 64s Ret KS | `|r|` ACF MAE | CRPS 2s / 10s / 60s | Cov80 2s / 10s / 60s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Persistence | 0.1725 | 0.4429 | 5.1548 | 0.1485 | **0.0353** | **2.18** | 0.2262 | 0.0340 | 0.3500 | 0.0459 | 0.105 / 0.425 / 0.902 | **0.885** / 0.605 / 0.370 |
| Gaussian VAR(1) | 0.0841 | 0.3091 | 0.1147 | 0.0267 | 0.0643 | 10.78 | 0.0589 | 0.0120 | 0.1289 | 0.0447 | 0.099 / 0.350 / 0.777 | 0.975 / 0.965 / 0.980 |
| k-NN (k=50) | **0.0158** | **0.0377** | **0.0042** | **0.0011** | 0.0853 | 13.08 | 0.1649 | 0.0285 | **0.0362** | 0.0227 | **0.092** / 0.339 / **0.688** | 0.925 / **0.915** / **0.920** |
| LOB GAN (sample6m_2s_cn0p05_flowfix_gapz, step 10,000) | 0.0369 | 0.0924 | 0.0189 | 0.0051 | 0.0670 | 10.05 | **0.0392** | **0.0097** | 0.0612 | **0.0125** | 0.095 / **0.331** / 0.715 | 0.935 / 0.935 / **0.920** |

_LOB GAN 95% bootstrap CIs (over test contexts): Price KS = 0.0369 [0.0324, 0.0443], Volume KS = 0.0670 [0.0656, 0.0697]._

## 3. Long-Horizon Stability — Test (June)

| Horizon | Final-64s Price KS | Final-64s Vol KS | Horizon Ret KS | Horizon Ret Std (Gen / Real) | Depth Drift (End/Start) | Spread Drift (End/Start) | Proj % | Blow-up / Collapse |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64s | 0.0369 | 0.0670 | 0.0612 | 1.74 / 1.53 | 1.013 | 1.004 | 0.92% | 0 / 0 (of 40000) |
| 5min | 0.0628 | 0.1859 | 0.1412 | 4.14 / 3.19 | 1.084 | 0.997 | 1.02% | 0 / 0 (of 4000) |
| 30min | 0.0553 | 0.4886 | 0.2492 | 10.23 / 7.32 | 1.424 | 0.993 | 1.04% | 0 / 0 (of 4000) |
| 1h | 0.0585 | 0.5449 | 0.2970 | 14.26 / 10.13 | 1.562 | 0.990 | 1.04% | 0 / 0 (of 4000) |

## 4. April Stress Test (2025-03-31 to 2025-04-17) vs Test (June)

| Period | 1-Step `dm` KS | 1-Step `sp` KS | `P(dm=0)` Gen (Real) | 64s Price KS | 64s Vol KS | 64s CRPS 60s (Cov80) | 30m Final Price KS | 30m Depth Drift | 30m Spread Drift | Real 64s RV Med (Train Pct) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Test (June) | 0.0141 | 0.0198 | 0.860 (0.877) | 0.0369 | 0.0670 | 0.715 (0.920) | 0.0553 | 1.424 | 0.993 | 1.73 (48.6%) |
| Stress (April) | 0.0227 | 0.0211 | 0.591 (0.609) | 0.0249 | 0.1373 | 2.074 (0.830) | 0.0700 | 2.076 | 0.966 | 3.46 (94.3%) |

