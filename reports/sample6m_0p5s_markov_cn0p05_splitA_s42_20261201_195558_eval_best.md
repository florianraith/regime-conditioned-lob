# LOB GAN Evaluation — Split A (0p5s)

- **Config**: `sample6m_0p5s_markov`
- **Run**: `sample6m_0p5s_markov_cn0p05_splitA_s42_20261201_195558` (`best.pt`, step `60,000`, val score `0.2433`, seed `42`)
- **Parameters**: 2,165,806 (history GRU 0, G 1,307,181, D 858,625)
- **Simulation speed**: 1.15 ms / 64 s block (~0.49 s / full session batched)

## 1. Baselines vs LOB GAN — Validation & Test One-Step Realism

| Model | Val Score | Val `dm` KS | Val `spread` KS | Test `dm` KS | Test `spread` KS | Test `dv_a1` KS | `P(dm=0)` Gen (Real) | `dv` Adj Corr | Rollout Proj % | Rollout Invalid % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Persistence | 0.6133 | 0.0223 | 0.0015 | 0.0229 | **0.0004** | 0.2982 | 1.000 (0.955) | +0.001 (-0.304) | **0.00%** | **0.0%** |
| Gaussian VAR(1) | 0.2745 | 0.0073 | 0.0082 | 0.0075 | 0.0086 | 0.2890 | 0.967 (0.955) | **-0.275** (-0.304) | 0.67% | 0.9% |
| k-NN (k=50) | **0.2283** | **0.0048** | **0.0002** | **0.0049** | 0.0013 | 0.3181 | 0.963 (0.955) | +0.248 (-0.304) | **0.00%** | **0.0%** |
| LOB GAN (sample6m_0p5s_markov, step 60,000) | 0.2433 | 0.0057 | 0.0022 | 0.0061 | 0.0047 | **0.1971** | **0.950** (0.955) | -0.258 (-0.304) | 0.80% | 26.1% |

## 2. Baselines vs LOB GAN — Test 64 s Block Realism & Forecasting (June)

| Model | Price KS | Price W1 | Price KL | Price JS | Vol KS | Vol W1 | Vol KL | Vol JS | 64s Ret KS | `|r|` ACF MAE | CRPS 2s / 10s / 60s | Cov80 2s / 10s / 60s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Persistence | 0.1264 | 0.3297 | 3.7237 | 0.1081 | **0.0451** | **3.68** | 0.5844 | 0.0585 | 0.3580 | 0.0456 | 0.115 / 0.292 / 1.067 | **0.875** / **0.740** / 0.315 |
| Gaussian VAR(1) | 0.0238 | 0.0672 | 0.0414 | 0.0060 | 0.1665 | 27.58 | 0.1393 | 0.0311 | 0.0450 | 0.0448 | 0.110 / 0.262 / 0.824 | 0.880 / 0.960 / 0.900 |
| k-NN (k=50) | 0.0397 | 0.1068 | 0.0168 | 0.0044 | 0.0857 | 13.12 | 0.1978 | 0.0340 | 0.1087 | 0.0265 | **0.107** / 0.257 / 0.876 | 0.890 / 0.910 / **0.850** |
| LOB GAN (sample6m_0p5s_markov, step 60,000) | **0.0194** | **0.0401** | **0.0106** | **0.0028** | 0.0659 | 9.37 | **0.0565** | **0.0130** | **0.0300** | **0.0111** | **0.107** / **0.252** / **0.799** | 0.910 / 0.935 / 0.865 |

_LOB GAN 95% bootstrap CIs (over test contexts): Price KS = 0.0194 [0.0166, 0.0310], Volume KS = 0.0659 [0.0629, 0.0733]._

## 3. Long-Horizon Stability — Test (June)

| Horizon | Final-64s Price KS | Final-64s Vol KS | Horizon Ret KS | Horizon Ret Std (Gen / Real) | Depth Drift (End/Start) | Spread Drift (End/Start) | Proj % | Blow-up / Collapse |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64s | 0.0194 | 0.0659 | 0.0300 | 1.55 / 1.59 | 1.011 | 1.001 | 0.80% | 0 / 0 (of 4000) |
| 5min | 0.0226 | 0.1503 | 0.0887 | 3.82 / 3.02 | 1.075 | 0.996 | 0.81% | 0 / 0 (of 800) |
| 30min | 0.0438 | 0.3407 | 0.2850 | 10.74 / 6.56 | 1.284 | 0.998 | 0.85% | 0 / 0 (of 800) |
| 1h | 0.0549 | 0.2564 | 0.2725 | 18.34 / 10.39 | 1.243 | 1.004 | 0.88% | 0 / 0 (of 800) |

## 4. April Stress Test (2025-03-31 to 2025-04-17) vs Test (June)

| Period | 1-Step `dm` KS | 1-Step `sp` KS | `P(dm=0)` Gen (Real) | 64s Price KS | 64s Vol KS | 64s CRPS 60s (Cov80) | 30m Final Price KS | 30m Depth Drift | 30m Spread Drift | Real 64s RV Med (Train Pct) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Test (June) | 0.0061 | 0.0047 | 0.950 (0.955) | 0.0194 | 0.0659 | 0.799 (0.865) | 0.0438 | 1.284 | 0.998 | 2.00 (49.1%) |
| Stress (April) | 0.0145 | 0.0013 | 0.794 (0.800) | 0.0458 | 0.1547 | 2.827 (0.725) | 0.1793 | 0.775 | 1.071 | 3.87 (92.8%) |

