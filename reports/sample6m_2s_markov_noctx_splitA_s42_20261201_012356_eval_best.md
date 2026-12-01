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

