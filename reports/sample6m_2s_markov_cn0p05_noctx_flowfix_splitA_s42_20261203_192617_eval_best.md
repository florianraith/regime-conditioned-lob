# LOB GAN Evaluation — Split A (2s)

- **Config**: `sample6m_2s_markov_cn0p05_noctx_flowfix`
- **Run**: `sample6m_2s_markov_cn0p05_noctx_flowfix_splitA_s42_20261203_192617` (`best.pt`, step `76,000`, val score `0.1305`, seed `42`)
- **Parameters**: 2,159,662 (history GRU 0, G 1,305,133, D 854,529)
- **Simulation speed**: 0.23 ms / 64 s block (~0.10 s / full session batched)

## 1. Baselines vs LOB GAN — Validation & Test One-Step Realism

| Model | Val Score | Val `dm` KS | Val `spread` KS | Test `dm` KS | Test `spread` KS | Test `dv_a1` KS | `P(dm=0)` Gen (Real) | `dv` Adj Corr | Rollout Proj % | Rollout Invalid % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Persistence | 0.7483 | 0.0621 | **0.0006** | 0.0614 | **0.0007** | 0.4592 | 1.000 (0.877) | +0.002 (-0.301) | 0.01% | 0.2% |
| Gaussian VAR(1) | 0.4081 | 0.0500 | 0.0130 | 0.0562 | 0.0158 | 0.1838 | 0.787 (0.877) | -0.278 (-0.301) | 1.19% | 0.8% |
| k-NN (k=50) | **0.1201** | **0.0103** | 0.0081 | **0.0108** | 0.0048 | 0.1928 | **0.885** (0.877) | +0.252 (-0.301) | **0.00%** | **0.0%** |
| LOB GAN (sample6m_2s_markov_cn0p05_noctx_flowfix, step 76,000) | 0.1305 | 0.0128 | 0.0094 | 0.0157 | 0.0083 | **0.0637** | 0.855 (0.877) | **-0.290** (-0.301) | 0.48% | 13.8% |

## 2. Baselines vs LOB GAN — Test 64 s Block Realism & Forecasting (June)

| Model | Price KS | Price W1 | Price KL | Price JS | Vol KS | Vol W1 | Vol KL | Vol JS | 64s Ret KS | `|r|` ACF MAE | CRPS 2s / 10s / 60s | Cov80 2s / 10s / 60s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Persistence | 0.1781 | 0.4523 | 5.1898 | 0.1501 | 0.0422 | **3.59** | 0.5239 | 0.0529 | 0.3700 | 0.0445 | 0.105 / 0.425 / 0.902 | **0.885** / 0.605 / 0.370 |
| Gaussian VAR(1) | 0.0917 | 0.2974 | 0.1130 | 0.0257 | 0.0673 | 11.03 | 0.0859 | 0.0165 | 0.1445 | 0.0441 | 0.100 / 0.351 / 0.781 | 0.975 / 0.960 / 0.985 |
| k-NN (k=50) | **0.0247** | **0.0645** | **0.0115** | **0.0030** | 0.0815 | 12.30 | 0.1738 | 0.0314 | **0.0483** | 0.0229 | 0.096 / 0.342 / **0.691** | 0.915 / **0.890** / **0.910** |
| LOB GAN (sample6m_2s_markov_cn0p05_noctx_flowfix, step 76,000) | 0.0470 | 0.1152 | 0.0221 | 0.0062 | **0.0414** | 6.50 | **0.0401** | **0.0099** | 0.0753 | **0.0175** | **0.095** / **0.336** / 0.727 | 0.945 / 0.925 / 0.930 |

_LOB GAN 95% bootstrap CIs (over test contexts): Price KS = 0.0470 [0.0362, 0.0603], Volume KS = 0.0414 [0.0430, 0.0493]._

## 3. Long-Horizon Stability — Test (June)

| Horizon | Final-64s Price KS | Final-64s Vol KS | Horizon Ret KS | Horizon Ret Std (Gen / Real) | Depth Drift (End/Start) | Spread Drift (End/Start) | Proj % | Blow-up / Collapse |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64s | 0.0470 | 0.0414 | 0.0753 | 1.87 / 1.47 | 0.997 | 1.003 | 0.48% | 0 / 0 (of 4000) |
| 5min | 0.0613 | 0.1165 | 0.0887 | 4.22 / 3.31 | 1.004 | 1.002 | 0.48% | 0 / 0 (of 800) |
| 30min | 0.0654 | 0.1957 | 0.1338 | 10.61 / 6.54 | 1.122 | 1.000 | 0.48% | 0 / 0 (of 800) |
| 1h | 0.0443 | 0.2475 | 0.1237 | 15.74 / 10.38 | 1.222 | 0.995 | 0.48% | 0 / 0 (of 800) |

## 4. April Stress Test (2025-03-31 to 2025-04-17) vs Test (June)

| Period | 1-Step `dm` KS | 1-Step `sp` KS | `P(dm=0)` Gen (Real) | 64s Price KS | 64s Vol KS | 64s CRPS 60s (Cov80) | 30m Final Price KS | 30m Depth Drift | 30m Spread Drift | Real 64s RV Med (Train Pct) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Test (June) | 0.0157 | 0.0083 | 0.855 (0.877) | 0.0470 | 0.0414 | 0.727 (0.930) | 0.0654 | 1.122 | 1.000 | 1.73 (48.6%) |
| Stress (April) | 0.0388 | 0.0423 | 0.534 (0.609) | 0.0581 | 0.1157 | 2.202 (0.835) | 0.1110 | 1.591 | 0.887 | 3.39 (93.5%) |

