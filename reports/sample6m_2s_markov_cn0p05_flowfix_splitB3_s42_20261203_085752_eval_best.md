# LOB GAN Evaluation — Split B3 (2s)

- **Config**: `sample6m_2s_markov_cn0p05_flowfix`
- **Run**: `sample6m_2s_markov_cn0p05_flowfix_splitB3_s42_20261203_085752` (`best.pt`, step `42,000`, val score `0.1259`, seed `42`)
- **Parameters**: 2,165,806 (history GRU 0, G 1,307,181, D 858,625)
- **Simulation speed**: 0.27 ms / 64 s block (~0.11 s / full session batched)

## 1. Baselines vs LOB GAN — Validation & Test One-Step Realism

| Model | Val Score | Val `dm` KS | Val `spread` KS | Test `dm` KS | Test `spread` KS | Test `dv_a1` KS | `P(dm=0)` Gen (Real) | `dv` Adj Corr | Rollout Proj % | Rollout Invalid % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Persistence | 0.7310 | 0.0561 | **0.0000** | 0.0653 | **0.0009** | 0.4550 | 1.000 (0.872) | +0.060 (-0.291) | 0.01% | 0.2% |
| Gaussian VAR(1) | 0.5724 | 0.1080 | 0.0103 | 0.1002 | 0.0129 | 0.1712 | 0.689 (0.872) | -0.267 (-0.291) | 1.26% | 0.7% |
| k-NN (k=50) | **0.0825** | **0.0028** | 0.0057 | **0.0076** | 0.0071 | 0.1705 | **0.876** (0.872) | +0.240 (-0.291) | **0.00%** | **0.0%** |
| LOB GAN (sample6m_2s_markov_cn0p05_flowfix, step 42,000) | 0.1259 | 0.0096 | 0.0106 | 0.0101 | 0.0099 | **0.0796** | 0.864 (0.872) | **-0.285** (-0.291) | 0.65% | 19.7% |

## 2. Baselines vs LOB GAN — Test 64 s Block Realism & Forecasting (June)

| Model | Price KS | Price W1 | Price KL | Price JS | Vol KS | Vol W1 | Vol KL | Vol JS | 64s Ret KS | `|r|` ACF MAE | CRPS 2s / 10s / 60s | Cov80 2s / 10s / 60s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Persistence | 0.1891 | 0.4672 | 5.4179 | 0.1586 | 0.0428 | **4.18** | 0.4922 | 0.0545 | 0.3820 | 0.0363 | 0.165 / 0.435 / 1.097 | **0.835** / 0.615 / 0.325 |
| Gaussian VAR(1) | 0.1265 | 0.5390 | 0.2065 | 0.0553 | 0.0607 | 9.74 | 0.0632 | 0.0140 | 0.1750 | 0.0369 | 0.156 / 0.394 / 0.960 | 0.975 / 0.975 / 0.975 |
| k-NN (k=50) | **0.0207** | **0.0517** | **0.0147** | **0.0038** | 0.1268 | 20.37 | 0.1326 | 0.0277 | 0.0470 | 0.0139 | **0.139** / 0.337 / 0.857 | 0.925 / **0.915** / **0.845** |
| LOB GAN (sample6m_2s_markov_cn0p05_flowfix, step 42,000) | 0.0287 | 0.0661 | 0.0155 | 0.0043 | **0.0359** | 5.88 | **0.0366** | **0.0089** | **0.0448** | **0.0110** | 0.140 / **0.329** / **0.820** | 0.915 / **0.915** / 0.875 |

_LOB GAN 95% bootstrap CIs (over test contexts): Price KS = 0.0287 [0.0234, 0.0467], Volume KS = 0.0359 [0.0383, 0.0452]._

## 3. Long-Horizon Stability — Test (June)

| Horizon | Final-64s Price KS | Final-64s Vol KS | Horizon Ret KS | Horizon Ret Std (Gen / Real) | Depth Drift (End/Start) | Spread Drift (End/Start) | Proj % | Blow-up / Collapse |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64s | 0.0287 | 0.0359 | 0.0448 | 1.63 / 1.58 | 0.995 | 1.006 | 0.65% | 0 / 0 (of 4000) |
| 5min | 0.0340 | 0.0796 | 0.0750 | 3.68 / 3.42 | 0.994 | 1.005 | 0.64% | 0 / 0 (of 800) |
| 30min | 0.0614 | 0.1110 | 0.0825 | 8.88 / 7.73 | 1.072 | 0.998 | 0.63% | 0 / 0 (of 800) |
| 1h | 0.0384 | 0.0945 | 0.1338 | 12.87 / 9.73 | 1.087 | 1.005 | 0.63% | 0 / 0 (of 800) |

