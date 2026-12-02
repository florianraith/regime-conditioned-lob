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

