# LOB GAN Evaluation — Split B0 (2s)

- **Config**: `sample6m_2s_markov_cn0p05`
- **Run**: `sample6m_2s_markov_cn0p05_splitB0_s42_20261201_222708` (`best.pt`, step `76,000`, val score `0.1620`, seed `42`)
- **Parameters**: 2,165,806 (history GRU 0, G 1,307,181, D 858,625)
- **Simulation speed**: 0.23 ms / 64 s block (~0.10 s / full session batched)

## 1. Baselines vs LOB GAN — Validation & Test One-Step Realism

| Model | Val Score | Val `dm` KS | Val `spread` KS | Test `dm` KS | Test `spread` KS | Test `dv_a1` KS | `P(dm=0)` Gen (Real) | `dv` Adj Corr | Rollout Proj % | Rollout Invalid % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Persistence | 0.7338 | 0.0704 | **0.0006** | 0.1203 | **0.0015** | 0.4741 | 1.000 (0.763) | -0.001 (-0.320) | 0.01% | 0.2% |
| Gaussian VAR(1) | 0.2693 | 0.0130 | 0.0146 | 0.0374 | 0.0270 | 0.0978 | 0.832 (0.763) | -0.246 (-0.320) | 1.11% | 1.4% |
| k-NN (k=50) | **0.1289** | 0.0124 | 0.0037 | **0.0217** | 0.0099 | 0.1436 | **0.791** (0.763) | +0.227 (-0.320) | **0.00%** | **0.0%** |
| LOB GAN (sample6m_2s_markov_cn0p05, step 76,000) | 0.1620 | **0.0045** | 0.0019 | 0.0279 | 0.0052 | **0.0634** | 0.714 (0.763) | **-0.249** (-0.320) | 1.19% | 31.0% |

## 2. Baselines vs LOB GAN — Test 64 s Block Realism & Forecasting (June)

| Model | Price KS | Price W1 | Price KL | Price JS | Vol KS | Vol W1 | Vol KL | Vol JS | 64s Ret KS | `|r|` ACF MAE | CRPS 2s / 10s / 60s | Cov80 2s / 10s / 60s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Persistence | 0.2447 | 0.7514 | 6.9974 | 0.2172 | **0.0328** | **4.43** | 0.6302 | 0.0570 | 0.4420 | 0.0779 | 0.215 / 0.693 / 1.670 | **0.780** / 0.465 / 0.195 |
| Gaussian VAR(1) | 0.0540 | 0.1869 | 0.0999 | 0.0115 | 0.0574 | 12.18 | **0.0541** | **0.0100** | 0.0563 | 0.0765 | 0.182 / 0.547 / **1.247** | 0.905 / 0.860 / **0.810** |
| k-NN (k=50) | 0.0421 | **0.1308** | 0.0168 | 0.0040 | 0.3114 | 64.51 | 0.3881 | 0.0900 | **0.0543** | 0.0338 | 0.175 / 0.533 / 1.260 | 0.940 / **0.850** / 0.835 |
| LOB GAN (sample6m_2s_markov_cn0p05, step 76,000) | **0.0358** | 0.1412 | **0.0125** | **0.0033** | 0.1131 | 21.82 | 0.0763 | 0.0194 | 0.0665 | **0.0104** | **0.174** / **0.518** / 1.261 | 0.960 / 0.875 / 0.895 |

_LOB GAN 95% bootstrap CIs (over test contexts): Price KS = 0.0358 [0.0288, 0.0531], Volume KS = 0.1131 [0.1022, 0.1232]._

## 3. Long-Horizon Stability — Test (June)

| Horizon | Final-64s Price KS | Final-64s Vol KS | Horizon Ret KS | Horizon Ret Std (Gen / Real) | Depth Drift (End/Start) | Spread Drift (End/Start) | Proj % | Blow-up / Collapse |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64s | 0.0358 | 0.1131 | 0.0665 | 2.70 / 2.46 | 0.957 | 1.006 | 1.19% | 0 / 0 (of 4000) |
| 5min | 0.0639 | 0.2946 | 0.1113 | 7.56 / 5.61 | 0.868 | 1.026 | 1.42% | 0 / 12 (of 800) |
| 30min | 0.0892 | 0.2531 | 0.2012 | 28.67 / 11.38 | 0.950 | 1.021 | 1.57% | 0 / 16 (of 800) |
| 1h | 0.1401 | 0.2887 | 0.3337 | 51.24 / 15.89 | 0.950 | 1.031 | 1.54% | 0 / 11 (of 800) |

