# LOB GAN Evaluation — Split B2 (2s)

- **Config**: `sample6m_2s_markov_cn0p05_flowfix`
- **Run**: `sample6m_2s_markov_cn0p05_flowfix_splitB2_s42_20261203_062344` (`best.pt`, step `46,000`, val score `0.0940`, seed `42`)
- **Parameters**: 2,165,806 (history GRU 0, G 1,307,181, D 858,625)
- **Simulation speed**: 0.23 ms / 64 s block (~0.10 s / full session batched)

## 1. Baselines vs LOB GAN — Validation & Test One-Step Realism

| Model | Val Score | Val `dm` KS | Val `spread` KS | Test `dm` KS | Test `spread` KS | Test `dv_a1` KS | `P(dm=0)` Gen (Real) | `dv` Adj Corr | Rollout Proj % | Rollout Invalid % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Persistence | 0.8610 | 0.0944 | **0.0026** | 0.0677 | 0.0021 | 0.4546 | 1.000 (0.866) | +0.149 (-0.301) | 0.01% | 0.2% |
| Gaussian VAR(1) | 0.5228 | 0.1059 | 0.0421 | 0.1191 | 0.0204 | 0.1908 | 0.652 (0.866) | **-0.249** (-0.301) | 1.26% | 0.8% |
| k-NN (k=50) | 0.1878 | 0.0201 | 0.0159 | 0.0287 | **0.0004** | 0.2822 | 0.821 (0.866) | +0.250 (-0.301) | **0.00%** | **0.0%** |
| LOB GAN (sample6m_2s_markov_cn0p05_flowfix, step 46,000) | **0.0940** | **0.0110** | 0.0088 | **0.0040** | 0.0007 | **0.0674** | **0.859** (0.866) | -0.231 (-0.301) | 0.49% | 15.0% |

## 2. Baselines vs LOB GAN — Test 64 s Block Realism & Forecasting (June)

| Model | Price KS | Price W1 | Price KL | Price JS | Vol KS | Vol W1 | Vol KL | Vol JS | 64s Ret KS | `|r|` ACF MAE | CRPS 2s / 10s / 60s | Cov80 2s / 10s / 60s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Persistence | 0.1760 | 0.4483 | 5.2049 | 0.1505 | **0.0424** | **4.40** | 0.4519 | 0.0437 | 0.3540 | 0.0716 | 0.092 / 0.325 / 1.025 | **0.900** / **0.695** / 0.350 |
| Gaussian VAR(1) | 0.1515 | 0.6334 | 0.2714 | 0.0704 | 0.0745 | 12.89 | 0.0846 | 0.0194 | 0.1982 | 0.0716 | 0.117 / 0.364 / 0.963 | 0.995 / 0.990 / 0.985 |
| k-NN (k=50) | 0.0779 | 0.2770 | 0.0687 | 0.0189 | 0.2007 | 35.83 | 0.3217 | 0.0782 | 0.1685 | 0.0437 | 0.083 / 0.288 / 0.865 | 0.965 / 0.970 / 0.950 |
| LOB GAN (sample6m_2s_markov_cn0p05_flowfix, step 46,000) | **0.0190** | **0.0551** | **0.0125** | **0.0024** | 0.0612 | 11.20 | **0.0492** | **0.0118** | **0.0297** | **0.0124** | **0.076** / **0.258** / **0.767** | 0.970 / 0.945 / **0.895** |

_LOB GAN 95% bootstrap CIs (over test contexts): Price KS = 0.0190 [0.0154, 0.0366], Volume KS = 0.0612 [0.0613, 0.0704]._

## 3. Long-Horizon Stability — Test (June)

| Horizon | Final-64s Price KS | Final-64s Vol KS | Horizon Ret KS | Horizon Ret Std (Gen / Real) | Depth Drift (End/Start) | Spread Drift (End/Start) | Proj % | Blow-up / Collapse |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64s | 0.0190 | 0.0612 | 0.0297 | 1.63 / 1.65 | 0.984 | 1.004 | 0.49% | 0 / 0 (of 4000) |
| 5min | 0.0338 | 0.1465 | 0.0825 | 3.83 / 3.79 | 0.953 | 1.004 | 0.52% | 0 / 0 (of 800) |
| 30min | 0.0894 | 0.2506 | 0.2075 | 10.21 / 11.29 | 0.889 | 1.012 | 0.55% | 0 / 0 (of 800) |
| 1h | 0.0780 | 0.2470 | 0.3037 | 16.51 / 13.58 | 0.925 | 1.008 | 0.57% | 0 / 0 (of 800) |

