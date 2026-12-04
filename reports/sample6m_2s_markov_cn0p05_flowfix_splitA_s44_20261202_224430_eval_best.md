# LOB GAN Evaluation — Split A (2s)

- **Config**: `sample6m_2s_markov_cn0p05_flowfix`
- **Run**: `sample6m_2s_markov_cn0p05_flowfix_splitA_s44_20261202_224430` (`best.pt`, step `98,000`, val score `0.0865`, seed `44`)
- **Parameters**: 2,165,806 (history GRU 0, G 1,307,181, D 858,625)
- **Simulation speed**: 0.23 ms / 64 s block (~0.10 s / full session batched)

## 1. Baselines vs LOB GAN — Validation & Test One-Step Realism

| Model | Val Score | Val `dm` KS | Val `spread` KS | Test `dm` KS | Test `spread` KS | Test `dv_a1` KS | `P(dm=0)` Gen (Real) | `dv` Adj Corr | Rollout Proj % | Rollout Invalid % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Persistence | 0.7483 | 0.0621 | **0.0006** | 0.0614 | **0.0007** | 0.4592 | 1.000 (0.877) | +0.002 (-0.301) | 0.01% | 0.2% |
| Gaussian VAR(1) | 0.4081 | 0.0500 | 0.0130 | 0.0562 | 0.0158 | 0.1838 | 0.787 (0.877) | -0.278 (-0.301) | 1.19% | 0.8% |
| k-NN (k=50) | 0.1201 | 0.0103 | 0.0081 | **0.0108** | 0.0048 | 0.1928 | **0.885** (0.877) | +0.252 (-0.301) | **0.00%** | **0.0%** |
| LOB GAN (sample6m_2s_markov_cn0p05_flowfix, step 98,000) | **0.0865** | **0.0066** | 0.0102 | 0.0115 | 0.0091 | **0.0772** | **0.869** (0.877) | **-0.303** (-0.301) | 0.75% | 23.7% |

## 2. Baselines vs LOB GAN — Test 64 s Block Realism & Forecasting (June)

| Model | Price KS | Price W1 | Price KL | Price JS | Vol KS | Vol W1 | Vol KL | Vol JS | 64s Ret KS | `|r|` ACF MAE | CRPS 2s / 10s / 60s | Cov80 2s / 10s / 60s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Persistence | 0.1781 | 0.4523 | 5.1898 | 0.1501 | 0.0422 | **3.59** | 0.5239 | 0.0529 | 0.3700 | 0.0445 | 0.105 / 0.425 / 0.902 | **0.885** / 0.605 / 0.370 |
| Gaussian VAR(1) | 0.0917 | 0.2974 | 0.1130 | 0.0257 | 0.0673 | 11.03 | 0.0859 | 0.0165 | 0.1445 | 0.0441 | 0.100 / 0.351 / 0.781 | 0.975 / 0.960 / 0.985 |
| k-NN (k=50) | **0.0247** | **0.0645** | **0.0115** | **0.0030** | 0.0815 | 12.30 | 0.1738 | 0.0314 | **0.0483** | 0.0229 | 0.096 / 0.342 / **0.691** | 0.915 / **0.890** / 0.910 |
| LOB GAN (sample6m_2s_markov_cn0p05_flowfix, step 98,000) | 0.0295 | 0.0652 | 0.0145 | 0.0041 | **0.0357** | 5.40 | **0.0380** | **0.0093** | 0.0535 | **0.0106** | **0.093** / **0.326** / 0.720 | 0.950 / 0.910 / **0.880** |

_LOB GAN 95% bootstrap CIs (over test contexts): Price KS = 0.0295 [0.0226, 0.0475], Volume KS = 0.0357 [0.0375, 0.0448]._

## 3. Long-Horizon Stability — Test (June)

| Horizon | Final-64s Price KS | Final-64s Vol KS | Horizon Ret KS | Horizon Ret Std (Gen / Real) | Depth Drift (End/Start) | Spread Drift (End/Start) | Proj % | Blow-up / Collapse |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64s | 0.0295 | 0.0357 | 0.0535 | 1.54 / 1.47 | 0.998 | 1.002 | 0.75% | 0 / 0 (of 4000) |
| 5min | 0.0369 | 0.0672 | 0.0538 | 3.54 / 3.31 | 0.993 | 0.995 | 0.74% | 0 / 0 (of 800) |
| 30min | 0.0333 | 0.1048 | 0.0675 | 21.17 / 6.54 | 1.031 | 1.000 | 0.76% | 0 / 0 (of 800) |
| 1h | 0.0263 | 0.0872 | 0.0525 | 39.44 / 10.38 | 1.054 | 1.003 | 0.76% | 0 / 0 (of 800) |

## 4. April Stress Test (2025-03-31 to 2025-04-17) vs Test (June)

| Period | 1-Step `dm` KS | 1-Step `sp` KS | `P(dm=0)` Gen (Real) | 64s Price KS | 64s Vol KS | 64s CRPS 60s (Cov80) | 30m Final Price KS | 30m Depth Drift | 30m Spread Drift | Real 64s RV Med (Train Pct) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Test (June) | 0.0115 | 0.0091 | 0.869 (0.877) | 0.0295 | 0.0357 | 0.720 (0.880) | 0.0333 | 1.031 | 1.000 | 1.73 (48.6%) |
| Stress (April) | 0.0209 | 0.0119 | 0.630 (0.609) | 0.0530 | 0.0910 | 2.148 (0.795) | 0.0759 | 0.778 | 1.040 | 3.39 (93.5%) |

