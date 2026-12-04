# LOB GAN Evaluation — Split A (0p5s)

- **Config**: `sample6m_0p5s_markov_cn0p05_flowfix`
- **Run**: `sample6m_0p5s_markov_cn0p05_flowfix_splitA_s42_20261203_140844` (`best.pt`, step `50,000`, val score `0.1342`, seed `42`)
- **Parameters**: 2,165,806 (history GRU 0, G 1,307,181, D 858,625)
- **Simulation speed**: 1.16 ms / 64 s block (~0.49 s / full session batched)

## 1. Baselines vs LOB GAN — Validation & Test One-Step Realism

| Model | Val Score | Val `dm` KS | Val `spread` KS | Test `dm` KS | Test `spread` KS | Test `dv_a1` KS | `P(dm=0)` Gen (Real) | `dv` Adj Corr | Rollout Proj % | Rollout Invalid % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Persistence | 0.6133 | 0.0223 | 0.0015 | 0.0229 | **0.0004** | 0.2982 | 1.000 (0.955) | +0.001 (-0.304) | **0.00%** | **0.0%** |
| Gaussian VAR(1) | 0.2745 | 0.0073 | 0.0082 | 0.0075 | 0.0086 | 0.2890 | 0.967 (0.955) | **-0.275** (-0.304) | 0.67% | 0.9% |
| k-NN (k=50) | 0.2283 | **0.0048** | **0.0002** | **0.0049** | 0.0013 | 0.3181 | 0.963 (0.955) | +0.248 (-0.304) | **0.00%** | **0.0%** |
| LOB GAN (sample6m_0p5s_markov_cn0p05_flowfix, step 50,000) | **0.1342** | 0.0054 | 0.0058 | 0.0066 | 0.0051 | **0.2106** | **0.949** (0.955) | -0.269 (-0.304) | 0.41% | 13.9% |

## 2. Baselines vs LOB GAN — Test 64 s Block Realism & Forecasting (June)

| Model | Price KS | Price W1 | Price KL | Price JS | Vol KS | Vol W1 | Vol KL | Vol JS | 64s Ret KS | `|r|` ACF MAE | CRPS 2s / 10s / 60s | Cov80 2s / 10s / 60s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Persistence | 0.1264 | 0.3297 | 3.7237 | 0.1081 | **0.0451** | **3.68** | 0.5844 | 0.0585 | 0.3580 | 0.0456 | 0.115 / 0.292 / 1.067 | **0.875** / **0.740** / 0.315 |
| Gaussian VAR(1) | **0.0238** | 0.0672 | 0.0414 | 0.0060 | 0.1665 | 27.58 | 0.1393 | 0.0311 | **0.0450** | 0.0448 | 0.110 / 0.262 / 0.824 | 0.880 / 0.960 / 0.900 |
| k-NN (k=50) | 0.0397 | 0.1068 | 0.0168 | 0.0044 | 0.0857 | 13.12 | 0.1978 | 0.0340 | 0.1087 | 0.0265 | **0.107** / 0.257 / 0.876 | 0.890 / 0.910 / **0.850** |
| LOB GAN (sample6m_0p5s_markov_cn0p05_flowfix, step 50,000) | 0.0246 | **0.0612** | **0.0124** | **0.0031** | 0.0557 | 8.87 | **0.0554** | **0.0127** | 0.0683 | **0.0107** | 0.108 / **0.248** / **0.798** | 0.910 / 0.945 / 0.860 |

_LOB GAN 95% bootstrap CIs (over test contexts): Price KS = 0.0246 [0.0196, 0.0420], Volume KS = 0.0557 [0.0557, 0.0657]._

## 3. Long-Horizon Stability — Test (June)

| Horizon | Final-64s Price KS | Final-64s Vol KS | Horizon Ret KS | Horizon Ret Std (Gen / Real) | Depth Drift (End/Start) | Spread Drift (End/Start) | Proj % | Blow-up / Collapse |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64s | 0.0246 | 0.0557 | 0.0683 | 1.52 / 1.59 | 1.003 | 1.001 | 0.41% | 0 / 0 (of 4000) |
| 5min | 0.0203 | 0.0974 | 0.1162 | 3.46 / 3.02 | 1.020 | 0.998 | 0.41% | 0 / 0 (of 800) |
| 30min | 0.0251 | 0.1976 | 0.1750 | 11.34 / 6.56 | 1.168 | 0.997 | 0.41% | 0 / 0 (of 800) |
| 1h | 0.0355 | 0.1365 | 0.1738 | 45.71 / 10.39 | 1.183 | 1.001 | 0.45% | 3 / 3 (of 800) |

## 4. April Stress Test (2025-03-31 to 2025-04-17) vs Test (June)

| Period | 1-Step `dm` KS | 1-Step `sp` KS | `P(dm=0)` Gen (Real) | 64s Price KS | 64s Vol KS | 64s CRPS 60s (Cov80) | 30m Final Price KS | 30m Depth Drift | 30m Spread Drift | Real 64s RV Med (Train Pct) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Test (June) | 0.0066 | 0.0051 | 0.949 (0.955) | 0.0246 | 0.0557 | 0.798 (0.860) | 0.0251 | 1.168 | 0.997 | 2.00 (49.1%) |
| Stress (April) | 0.0093 | 0.0032 | 0.799 (0.800) | 0.0469 | 0.1016 | 2.522 (0.785) | 0.1418 | 0.869 | 1.057 | 3.87 (92.8%) |

