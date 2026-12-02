# LOB GAN Evaluation — Split B1 (2s)

- **Config**: `sample6m_2s_markov_cn0p05`
- **Run**: `sample6m_2s_markov_cn0p05_splitB1_s42_20261202_005811` (`best.pt`, step `28,000`, val score `0.1515`, seed `42`)
- **Parameters**: 2,165,806 (history GRU 0, G 1,307,181, D 858,625)
- **Simulation speed**: 0.23 ms / 64 s block (~0.10 s / full session batched)

## 1. Baselines vs LOB GAN — Validation & Test One-Step Realism

| Model | Val Score | Val `dm` KS | Val `spread` KS | Test `dm` KS | Test `spread` KS | Test `dv_a1` KS | `P(dm=0)` Gen (Real) | `dv` Adj Corr | Rollout Proj % | Rollout Invalid % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Persistence | 0.8841 | 0.1035 | **0.0021** | 0.1719 | **0.0028** | 0.4784 | 1.000 (0.663) | +0.002 (-0.313) | 0.03% | 1.4% |
| Gaussian VAR(1) | 0.2414 | 0.0229 | 0.0295 | 0.0446 | 0.0650 | 0.1103 | 0.749 (0.663) | -0.267 (-0.313) | 1.41% | 9.5% |
| k-NN (k=50) | 0.1631 | 0.0184 | 0.0082 | 0.0539 | 0.0151 | 0.1346 | 0.744 (0.663) | +0.379 (-0.313) | **0.01%** | **0.0%** |
| LOB GAN (sample6m_2s_markov_cn0p05, step 28,000) | **0.1515** | **0.0036** | 0.0061 | **0.0120** | 0.0102 | **0.0472** | **0.672** (0.663) | **-0.287** (-0.313) | 2.17% | 54.5% |

## 2. Baselines vs LOB GAN — Test 64 s Block Realism & Forecasting (June)

| Model | Price KS | Price W1 | Price KL | Price JS | Vol KS | Vol W1 | Vol KL | Vol JS | 64s Ret KS | `|r|` ACF MAE | CRPS 2s / 10s / 60s | Cov80 2s / 10s / 60s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Persistence | 0.2522 | 1.3133 | 7.6553 | 0.2436 | **0.0323** | **4.02** | 0.3749 | 0.0280 | 0.4260 | 0.2709 | 0.325 / 0.863 / 2.590 | 0.680 / 0.450 / 0.175 |
| Gaussian VAR(1) | 0.0620 | 0.5840 | 0.2215 | 0.0267 | 0.0726 | 14.10 | 0.0503 | 0.0103 | 0.0570 | 0.2707 | 0.278 / 0.688 / 2.024 | 0.860 / **0.835** / 0.720 |
| k-NN (k=50) | 0.0368 | 0.4256 | 0.0233 | 0.0057 | 0.4025 | 89.94 | 0.4885 | 0.1202 | **0.0513** | 0.1825 | 0.276 / 0.688 / 2.031 | **0.850** / 0.850 / **0.795** |
| LOB GAN (sample6m_2s_markov_cn0p05, step 28,000) | **0.0334** | **0.4153** | **0.0148** | **0.0038** | 0.0841 | 13.46 | **0.0387** | **0.0094** | 0.0670 | **0.1773** | **0.256** / **0.647** / **1.907** | 0.930 / 0.900 / **0.805** |

_LOB GAN 95% bootstrap CIs (over test contexts): Price KS = 0.0334 [0.0257, 0.0553], Volume KS = 0.0841 [0.0769, 0.0944]._

## 3. Long-Horizon Stability — Test (June)

| Horizon | Final-64s Price KS | Final-64s Vol KS | Horizon Ret KS | Horizon Ret Std (Gen / Real) | Depth Drift (End/Start) | Spread Drift (End/Start) | Proj % | Blow-up / Collapse |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64s | 0.0334 | 0.0841 | 0.0670 | 3.56 / 10.07 | 0.986 | 1.002 | 2.17% | 0 / 51 (of 4000) |
| 5min | 0.0439 | 0.2548 | 0.1000 | 8.40 / 13.85 | 0.967 | 1.026 | 3.83% | 0 / 213 (of 800) |
| 30min | 0.0739 | 0.4132 | 0.1113 | 22.23 / 18.64 | 1.163 | 1.091 | 8.67% | 0 / 345 (of 800) |
| 1h | 0.0448 | 0.4105 | 0.2213 | 35.85 / 23.65 | 1.239 | 1.077 | 8.51% | 0 / 306 (of 800) |

