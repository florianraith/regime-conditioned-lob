# LOB GAN Evaluation — Split A (2s)

- **Config**: `sample6m_2s_markov_noflow`
- **Run**: `sample6m_2s_markov_noflow_splitA_s42_20261201_034807` (`best.pt`, step `94,000`, val score `0.2587`, seed `42`)
- **Parameters**: 2,161,966 (history GRU 0, G 1,305,901, D 856,065)
- **Simulation speed**: 0.23 ms / 64 s block (~0.10 s / full session batched)

## 1. Baselines vs LOB GAN — Validation & Test One-Step Realism

| Model | Val Score | Val `dm` KS | Val `spread` KS | Test `dm` KS | Test `spread` KS | Test `dv_a1` KS | `P(dm=0)` Gen (Real) | `dv` Adj Corr | Rollout Proj % | Rollout Invalid % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Persistence | 0.7483 | 0.0621 | **0.0006** | 0.0614 | **0.0007** | 0.4592 | 1.000 (0.877) | +0.002 (-0.301) | 0.01% | 0.2% |
| Gaussian VAR(1) | 0.4081 | 0.0500 | 0.0130 | 0.0562 | 0.0158 | 0.1838 | 0.787 (0.877) | -0.278 (-0.301) | 1.19% | 0.8% |
| k-NN (k=50) | **0.1201** | 0.0103 | 0.0081 | 0.0108 | 0.0048 | 0.1928 | 0.885 (0.877) | +0.252 (-0.301) | **0.00%** | **0.0%** |
| LOB GAN (sample6m_2s_markov_noflow, step 94,000) | 0.2587 | **0.0077** | 0.0091 | **0.0104** | 0.0090 | **0.0542** | **0.872** (0.877) | **-0.308** (-0.301) | 1.27% | 27.4% |

## 2. Baselines vs LOB GAN — Test 64 s Block Realism & Forecasting (June)

| Model | Price KS | Price W1 | Price KL | Price JS | Vol KS | Vol W1 | Vol KL | Vol JS | 64s Ret KS | `|r|` ACF MAE | CRPS 2s / 10s / 60s | Cov80 2s / 10s / 60s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Persistence | 0.1781 | 0.4523 | 5.1898 | 0.1501 | **0.0422** | **3.59** | 0.5239 | 0.0529 | 0.3700 | 0.0445 | 0.105 / 0.425 / 0.902 | **0.885** / 0.605 / 0.370 |
| Gaussian VAR(1) | 0.0917 | 0.2974 | 0.1130 | 0.0257 | 0.0673 | 11.03 | **0.0859** | **0.0165** | 0.1445 | 0.0441 | 0.100 / 0.351 / 0.781 | 0.975 / 0.960 / 0.985 |
| k-NN (k=50) | **0.0247** | **0.0645** | **0.0115** | **0.0030** | 0.0815 | 12.30 | 0.1738 | 0.0314 | **0.0483** | **0.0229** | 0.096 / 0.342 / **0.691** | 0.915 / **0.890** / **0.910** |
| LOB GAN (sample6m_2s_markov_noflow, step 94,000) | 0.0693 | 0.2517 | 0.0643 | 0.0183 | 0.1160 | 22.02 | 0.0910 | 0.0250 | 0.1410 | 0.0474 | **0.095** / **0.338** / 0.796 | 0.935 / **0.890** / 0.960 |

_LOB GAN 95% bootstrap CIs (over test contexts): Price KS = 0.0693 [0.0610, 0.0850], Volume KS = 0.1160 [0.1130, 0.1227]._

## 3. Long-Horizon Stability — Test (June)

| Horizon | Final-64s Price KS | Final-64s Vol KS | Horizon Ret KS | Horizon Ret Std (Gen / Real) | Depth Drift (End/Start) | Spread Drift (End/Start) | Proj % | Blow-up / Collapse |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64s | 0.0693 | 0.1160 | 0.1410 | 2.74 / 1.47 | 0.879 | 1.034 | 1.27% | 0 / 0 (of 4000) |
| 5min | 0.1366 | 0.9026 | 0.4775 | 8.79 / 3.31 | 0.348 | 0.958 | 11.41% | 0 / 755 (of 800) |
| 30min | 0.1115 | 0.9709 | 0.2850 | 11.99 / 6.54 | 0.623 | 0.999 | 29.05% | 0 / 800 (of 800) |
| 1h | 0.1181 | 0.9293 | 0.5175 | 17.78 / 10.38 | 0.892 | 0.975 | 30.66% | 0 / 800 (of 800) |

## 4. April Stress Test (2025-03-31 to 2025-04-17) vs Test (June)

| Period | 1-Step `dm` KS | 1-Step `sp` KS | `P(dm=0)` Gen (Real) | 64s Price KS | 64s Vol KS | 64s CRPS 60s (Cov80) | 30m Final Price KS | 30m Depth Drift | 30m Spread Drift | Real 64s RV Med (Train Pct) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Test (June) | 0.0104 | 0.0090 | 0.872 (0.877) | 0.0693 | 0.1160 | 0.796 (0.960) | 0.1115 | 0.623 | 0.999 | 1.73 (48.6%) |
| Stress (April) | 0.0258 | 0.0044 | 0.616 (0.609) | 0.0788 | 0.1486 | 2.661 (0.840) | 0.2303 | 1.018 | 0.981 | 3.39 (93.5%) |

