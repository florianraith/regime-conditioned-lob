# LOB GAN Evaluation — Split B1 (2s)

- **Config**: `sample6m_2s_markov_cn0p05_flowfix`
- **Run**: `sample6m_2s_markov_cn0p05_flowfix_splitB1_s42_20261203_035110` (`best.pt`, step `40,000`, val score `0.1261`, seed `42`)
- **Parameters**: 2,165,806 (history GRU 0, G 1,307,181, D 858,625)
- **Simulation speed**: 0.24 ms / 64 s block (~0.10 s / full session batched)

## 1. Baselines vs LOB GAN — Validation & Test One-Step Realism

| Model | Val Score | Val `dm` KS | Val `spread` KS | Test `dm` KS | Test `spread` KS | Test `dv_a1` KS | `P(dm=0)` Gen (Real) | `dv` Adj Corr | Rollout Proj % | Rollout Invalid % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Persistence | 0.8841 | 0.1035 | **0.0021** | 0.1719 | **0.0028** | 0.4784 | 1.000 (0.663) | +0.002 (-0.313) | 0.03% | 1.4% |
| Gaussian VAR(1) | 0.2414 | 0.0229 | 0.0295 | 0.0446 | 0.0650 | 0.1103 | 0.749 (0.663) | -0.267 (-0.313) | 1.41% | 9.5% |
| k-NN (k=50) | 0.1631 | 0.0184 | 0.0082 | 0.0539 | 0.0151 | 0.1346 | 0.744 (0.663) | +0.379 (-0.313) | **0.01%** | **0.0%** |
| LOB GAN (sample6m_2s_markov_cn0p05_flowfix, step 40,000) | **0.1261** | **0.0064** | 0.0050 | **0.0089** | 0.0109 | **0.0396** | **0.667** (0.663) | **-0.280** (-0.313) | 1.16% | 28.6% |

## 2. Baselines vs LOB GAN — Test 64 s Block Realism & Forecasting (June)

| Model | Price KS | Price W1 | Price KL | Price JS | Vol KS | Vol W1 | Vol KL | Vol JS | 64s Ret KS | `|r|` ACF MAE | CRPS 2s / 10s / 60s | Cov80 2s / 10s / 60s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Persistence | 0.2522 | 1.3133 | 7.6553 | 0.2436 | **0.0323** | **4.02** | 0.3749 | 0.0280 | 0.4260 | 0.2709 | 0.325 / 0.863 / 2.590 | 0.680 / 0.450 / 0.175 |
| Gaussian VAR(1) | 0.0620 | 0.5840 | 0.2215 | 0.0267 | 0.0726 | 14.10 | 0.0503 | 0.0103 | 0.0570 | 0.2707 | 0.278 / 0.688 / 2.024 | 0.860 / **0.835** / 0.720 |
| k-NN (k=50) | 0.0368 | 0.4256 | 0.0233 | 0.0057 | 0.4025 | 89.94 | 0.4885 | 0.1202 | **0.0513** | 0.1825 | 0.276 / 0.688 / 2.031 | **0.850** / 0.850 / 0.795 |
| LOB GAN (sample6m_2s_markov_cn0p05_flowfix, step 40,000) | **0.0353** | **0.4130** | **0.0170** | **0.0043** | 0.0651 | 13.75 | **0.0421** | **0.0101** | 0.0650 | **0.1800** | **0.254** / **0.659** / **1.960** | 0.930 / 0.910 / **0.800** |

_LOB GAN 95% bootstrap CIs (over test contexts): Price KS = 0.0353 [0.0270, 0.0484], Volume KS = 0.0651 [0.0647, 0.0739]._

## 3. Long-Horizon Stability — Test (June)

| Horizon | Final-64s Price KS | Final-64s Vol KS | Horizon Ret KS | Horizon Ret Std (Gen / Real) | Depth Drift (End/Start) | Spread Drift (End/Start) | Proj % | Blow-up / Collapse |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64s | 0.0353 | 0.0651 | 0.0650 | 3.53 / 10.07 | 0.998 | 1.000 | 1.16% | 0 / 3 (of 4000) |
| 5min | 0.0616 | 0.1348 | 0.1237 | 8.54 / 13.85 | 1.004 | 0.995 | 1.36% | 0 / 48 (of 800) |
| 30min | 0.0745 | 0.1743 | 0.2150 | 24.41 / 18.64 | 1.045 | 1.006 | 1.87% | 0 / 88 (of 800) |
| 1h | 0.0548 | 0.1829 | 0.2950 | 36.66 / 23.65 | 1.097 | 1.002 | 1.49% | 0 / 44 (of 800) |

